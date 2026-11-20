#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-/scratch/wge2/conda/envs/qobmtohe/bin/python}
PROJECT_DIR=${PROJECT_DIR:-/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2}
OUTPUT_DIR=${OUTPUT_DIR:-${PROJECT_DIR}/tile_manifests_512_v1}
"${PYTHON}" -u "${PROJECT_DIR}/scripts/build_tile_manifests.py" \
    --input-dir "${PROJECT_DIR}/inputs" \
    --results-roots "${PROJECT_DIR}/major_structures_all_v1" "${PROJECT_DIR}/major_structures_retry_v2" \
    --pairs "${PROJECT_DIR}/manifest/pair_transformations.tsv" \
    --tile-size 512 --stride 512 --output-dir "${OUTPUT_DIR}"
