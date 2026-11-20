#!/usr/bin/env bash
# Paste below your own #SBATCH header, or source from your submitted script.
set -euo pipefail

PYTHON="${PYTHON:-/scratch/wge2/conda/envs/qobmtohe/bin/python}"
PROJECT_DIR="${PROJECT_DIR:-/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2}"
CROP_FILE="${CROP_FILE:-${PROJECT_DIR}/structure_AA21219-1_ROI1_v1/original_crop.tif}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-manual}}"
RUN_DIR="${RUN_DIR:-${PROJECT_DIR}/qpi_hypotheses_${RUN_TAG}}"
SCRIPT="${PROJECT_DIR}/scripts/qpi_hypothesis_test.py"

test -f "${CROP_FILE}"
test -f "${SCRIPT}"
"${PYTHON}" -c 'import numpy, scipy, PIL, tifffile, matplotlib; print("Dependencies OK", flush=True)'
mkdir "${RUN_DIR}"
export MPLCONFIGDIR="${RUN_DIR}/mpl_cache"
export XDG_CACHE_HOME="${RUN_DIR}/cache"

# H1: unknown linear phase encoding. Smaller span and prior 1-radian setting.
"${PYTHON}" -u "${SCRIPT}" --crop-file "${CROP_FILE}" --output-dir "${RUN_DIR}/H1_phase_span025" --hypothesis phase --phase-span 0.25
"${PYTHON}" -u "${SCRIPT}" --crop-file "${CROP_FILE}" --output-dir "${RUN_DIR}/H1_phase_span100" --hypothesis phase --phase-span 1.0

# H2: OPD hypothesis; both numerical quantities below are assumptions.
"${PYTHON}" -u "${SCRIPT}" --crop-file "${CROP_FILE}" --output-dir "${RUN_DIR}/H2_opd_100nm_lambda550" --hypothesis opd --opd-span-nm 100 --wavelength-nm 550

# H3: one complete 16-bit code interval assumed to represent one phase cycle.
"${PYTHON}" -u "${SCRIPT}" --crop-file "${CROP_FILE}" --output-dir "${RUN_DIR}/H3_wrapped_code65536" --hypothesis wrapped --wrap-code-period 65536 --wrap-code-zero 0

# H4: directional derivative hypotheses; missing directional information is not recovered.
"${PYTHON}" -u "${SCRIPT}" --crop-file "${CROP_FILE}" --output-dir "${RUN_DIR}/H4_gradient_x" --hypothesis gradient-x --phase-span 0.25 --regularization 0.002
"${PYTHON}" -u "${SCRIPT}" --crop-file "${CROP_FILE}" --output-dir "${RUN_DIR}/H4_gradient_y" --hypothesis gradient-y --phase-span 0.25 --regularization 0.002

# H5: exploratory off-axis carrier selection, not a generic hologram reconstruction.
"${PYTHON}" -u "${SCRIPT}" --crop-file "${CROP_FILE}" --output-dir "${RUN_DIR}/H5_offaxis_candidate" --hypothesis hologram --carrier-min-radius 0.03 --sideband-radius 0.015

# H6: already intensity/contrast data. Linear and inverted baselines.
"${PYTHON}" -u "${SCRIPT}" --crop-file "${CROP_FILE}" --output-dir "${RUN_DIR}/H6_existing_intensity" --hypothesis intensity

# H7: unknown processed image. Empirical tone mapping, not physical restoration.
"${PYTHON}" -u "${SCRIPT}" --crop-file "${CROP_FILE}" --output-dir "${RUN_DIR}/H7_processed_asinh" --hypothesis processed --asinh-scale 0.1

printf 'Completed hypothesis comparisons: %s\n' "${RUN_DIR}"
