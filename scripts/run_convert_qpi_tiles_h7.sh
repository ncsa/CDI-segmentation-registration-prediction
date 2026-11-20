#!/usr/bin/env bash
# Body for your existing Slurm script; no #SBATCH resource directives.
set -euo pipefail
PYTHON=${PYTHON:-/scratch/wge2/conda/envs/qobmtohe/bin/python}
PROJECT_DIR=${PROJECT_DIR:-/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2}

"${PYTHON}" -u "${PROJECT_DIR}/scripts/convert_qpi_tiles_h7.py" \
    --paired-dir "${PROJECT_DIR}/paired_tiles_tiff_512_v1" \
    --asinh-scale 0.1 --bit-depth 8
