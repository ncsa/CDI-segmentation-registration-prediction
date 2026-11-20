# Fine-tune Evaluation — QPI → virtual H&E

---

## 1. Principle

The virtual H&E is evaluated on preservation of biological features: nuclei are present,
cell types are correct, and nuclear morphology / texture are preserved. Each criterion
is measured as downstream agreement — the same H&E tool is run on the real H&E and on the
virtual H&E of the same tissue, and the two outputs are compared. Tool predictions on real H&E are the
reference, not independently annotated biological ground truth. Expert manual verification is unavailable; conclusions must be limited to automated downstream agreement.

---

## 2. Metrics

### 2.1 Nuclei present

Segment nuclei on both images. Match nuclei one-to-one within a predefined centroid-distance tolerance. This is an evaluation matching rule, not a registration step; its value and units remain to be chosen.

- **Recall:** fraction of real nuclei recovered in the virtual image (missing nuclei).
- **Precision:** fraction of virtual nuclei that exist in the real image (hallucinated
  nuclei).
- **F1:** summary of both.

### 2.2 Cell types correct

Classify each matched nucleus on both images with an H&E cell classifier.

- **Per-class agreement** and **Cohen's kappa**.
- **Confusion matrix** showing which cell types are confused.

### 2.3 Substructures correct

- **Per-nucleus morphology** on matched nuclei, from the hematoxylin channel: area, shape,
  internal texture.

---

## 3. Protocol

- Six large paired samples are available; patient identities and independence are unknown. Train / validation / held-out split strategy is pending discussion; random within-image patch splitting is not an approved final protocol.
- Baseline: the original SPAGHETTI checkpoint on the same held-out QPI.
- Both fine-tuning options are evaluated on the same held-out set with the same tools.

---

## 4. Software

| Purpose | Package | Licence | Notes |
|---|---|---|---|
| Nuclei present | **StarDist** (`2D_versatile_he`) | BSD-3-Clause | In the `stardist` env. Pretrained on H&E. |
| Nuclei present | **Cellpose** | BSD-3-Clause (HHMI) | In the `cellpose` env. |
| Nuclei + cell types | **CellViT / CellViT++** | Apache-2.0 with Commons Clause (non-commercial), citation required | Segments and classifies every nucleus in one pass. |
| Nuclei + cell types | **HoVer-Net**, via **TIAToolbox** | TIAToolbox code BSD-3-Clause; HoVer-Net code MIT; weights under a separate licence listed in TIAToolbox's docs | CoNSeP-trained model (colorectal tissue). |
| Substructures (stain separation) | **scikit-image** `color.rgb2hed`, `measure.regionprops` | BSD-3-Clause | Hematoxylin channel; per-nucleus area, shape, texture. |
| Substructures (nuclear features) | **HistomicsTK** | Apache-2.0 | Colour deconvolution and standard nuclear morphometry / texture features. |
| Matching nuclei between real and virtual | **SciPy** `optimize.linear_sum_assignment`, `spatial.cKDTree` | BSD-3-Clause | One-to-one matching within the distance tolerance. |
| Agreement statistics | **scikit-learn** `confusion_matrix`, `cohen_kappa_score` | BSD-3-Clause | Per-class cell-type agreement. |
| Visual inspection | **QuPath** | GPL-3.0 | Overlay detections from both images for spot checks. |

## Confirmed execution conventions (2026-10-20)

- CONCH and tissue-compartment mapping are excluded from the entire plan.
- Use `cellpose` for segmentation. A separate `palom` environment is now planned for H&E-to-QPI affine registration; see PALOM_SETUP.md.
- User supplies existing SBATCH, environment activation, and export templates.
- Run scripts through the environment interpreter: `"${PYTHON}" "${PROJECT_DIR}/scripts/script.py" [options]`.
- Expert manual verification is unavailable; report automated agreement with real-H&E tool predictions, not clinical accuracy.

## Registration update (2026-10-20)

The actual inventory contains 19 candidate pairs across six samples, all with different QPI/H&E dimensions. Use `register_pairs_palom.py` before spatial splitting/cropping. QPI remains fixed, registered H&E is saved separately, and accepted `registration_manifest.tsv` rows will feed downstream preparation. First inspect a one-pair trial; global affine only initially. Setup and commands: [PALOM_SETUP.md](PALOM_SETUP.md). Original images remain unchanged.
