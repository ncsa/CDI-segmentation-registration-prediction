#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-/scratch/wge2/conda/envs/qobmtohe/bin/python}
PROJECT_DIR=${PROJECT_DIR:-/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2}
MANIFEST_DIR=${MANIFEST_DIR:-${PROJECT_DIR}/tile_manifests_512_v1}
OUTPUT_DIR=${OUTPUT_DIR:-${PROJECT_DIR}/paired_tiles_tiff_512_v1}
"${PYTHON}" -u "${PROJECT_DIR}/scripts/export_aligned_tiles.py" \
    --manifest-dir "${MANIFEST_DIR}" --output-dir "${OUTPUT_DIR}" "$@"
