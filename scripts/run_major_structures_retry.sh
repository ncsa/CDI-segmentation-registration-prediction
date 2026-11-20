#!/usr/bin/env bash
# Insert this body in your existing Slurm template, or call it from that template.
set -euo pipefail
PYTHON=${PYTHON:-/scratch/wge2/conda/envs/qobmtohe/bin/python}
PROJECT_DIR=${PROJECT_DIR:-/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2}
OUTPUT_DIR=${OUTPUT_DIR:-${PROJECT_DIR}/major_structures_retry_v2}
"${PYTHON}" -u "${PROJECT_DIR}/scripts/register_all_major_structures.py" \
    --input-dir "${PROJECT_DIR}/inputs" \
    --manifest "${PROJECT_DIR}/manifest/major_structures_retry.tsv" \
    --output-dir "${OUTPUT_DIR}" \
    --crop-size 8096 --fit-crop \
    --search-size 2048 --sigmas 1 1.5 2 3 4 8 \
    --scale-min 0.97 --scale-max 1.03 --nfeatures 12000 \
    --ratio 0.85 --ransac-pixels 5
