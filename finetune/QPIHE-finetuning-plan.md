# QPI → virtual H&E fine-tuning plan

The [current run guide](FINETUNING_RUN.md) defines the cell-level training objective and cluster commands. Training uses a derivative-free weight search, with candidate acceptance based on training cell-level loss and checkpoint selection based on validation cell-level loss.

---

## Pre-training and training

| # | Script | Env | What it does | Goal | Input | Output |
|---|---|---|---|---|---|---|
| 1a | `crop_pairs.py` | `eval` | Measures each image's size and crops matching QPI/H&E tiles from the pairs as given | Tile the paired images | QPI/H&E image pairs | One tile directory pair (`QPI/`, `HE/`) per H&E image + paired QPI file |
| 1b | `split_pairs.py` | `eval` | Assigns tiles using the split strategy to be agreed, preserving sample IDs and spatial coordinates | Build the paired fine-tuning set | Tile directories from 1a | `train.tsv`, `validation.tsv`, `heldout.tsv` listing relative QPI/HE tile paths |
| 2a | `train_turbo.py` | model and analyzer environments | Proposes updates to U-Net LoRA B and the first convolution and retains updates that improve training cell-level loss | Fine-tune on numerical QPI or H7 | Train TIFF pairs | Candidate weights and cell-level loss history |
| 2b | `train_spaghetti.py` | model and analyzer environments | Proposes updates to the last forward-generator convolution starting from the original checkpoint and retains updates that improve training cell-level loss | Fine-tune on numerical QPI or H7 | Train TIFF pairs and original checkpoint | Candidate weights and cell-level loss history |

---

## Downstream: training reference, run per checkpoint

| # | Script | Env | What it does | Goal | Input | Output |
|---|---|---|---|---|---|---|
| 3a | `infer_turbo.py` | `turbo` | Generates virtual H&E from QPI | Images to score for Option 1 | Checkpoint; validation QPI | Virtual H&E (8-bit RGB) |
| 3b | `run_spaghetti.py` | `spaghetti` | Generates virtual H&E from QPI, with sizes measured | Images to score for Option 2 and the baseline | Checkpoint (retrained or original); validation QPI | Virtual H&E (8-bit RGB) |
| 4 | `nuclei_stardist.py` | `stardist` | Segments nuclei with `2D_versatile_he` | Nuclei present | Real and virtual H&E | Nucleus label images; centroids |
| 5 | `nuclei_cellpose.py` | `cellpose` | Segments nuclei with `cpsam` | Nuclei present (second segmenter) | Real and virtual H&E | Nucleus label images; centroids |
| 6 | `celltypes_cellvit.py` | `cellvit` | Segments and classifies every nucleus | Cell types correct | Real and virtual H&E | Per-nucleus class, centroid, contour |
| 7 | `celltypes_hovernet.py` | `tiatoolbox` | Segments and classifies nuclei with the CoNSeP model | Cell types correct (colorectal-trained model) | Real and virtual H&E | Per-nucleus class, centroid, contour |
| 10 | `score_checkpoint.py` | `eval` | Matches nuclei one-to-one within the predefined centroid-distance tolerance and computes the metrics below | Training reference: checkpoint selection and stopping | Outputs of steps 4–7 | One row per checkpoint |
| 11 | `reference_chain.sh` | analyzer and eval interpreters | Runs one nucleus tool and scores a rendered checkpoint | Produce the training and validation loss inputs | Real H&E and rendered H&E | Per-tool cell-level scores |

Step 10 computes, for each checkpoint:

- **Nuclei present:** precision, recall and F1.
- **Cell types correct:** per-class agreement, Cohen's kappa and the confusion matrix.
- **Substructures correct:** morphology of matched nuclei from the hematoxylin channel.

---

## Final held-out evaluation

Inference, nuclei analysis, and scoring run once on the held-out set, on the selected checkpoint and on the original
SPAGHETTI checkpoint as the baseline.

## Confirmed execution conventions (2026-10-20)

- CONCH and tissue-compartment mapping are excluded from the entire plan.
- Use `cellpose` for segmentation. A separate `palom` environment is now planned for H&E-to-QPI affine registration; see PALOM_SETUP.md.
- User supplies existing SBATCH, environment activation, and export templates.
- Run scripts through the environment interpreter: `"${PYTHON}" "${PROJECT_DIR}/scripts/script.py" [options]`.
- Expert manual verification is unavailable; report automated agreement with real-H&E tool predictions, not clinical accuracy.

## Registration update (2026-10-20)

The actual inventory contains 19 candidate pairs across six samples, all with different QPI/H&E dimensions. Use `register_pairs_palom.py` before spatial splitting/cropping. QPI remains fixed, registered H&E is saved separately, and accepted `registration_manifest.tsv` rows will feed downstream preparation. First inspect a one-pair trial; global affine only initially. Setup and commands: [PALOM_SETUP.md](PALOM_SETUP.md). Original images remain unchanged.
