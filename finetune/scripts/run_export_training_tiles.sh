#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-/scratch/wge2/conda/envs/qobmtohe/bin/python}
PROJECT_DIR=${PROJECT_DIR:-/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2}
MANIFEST_DIR=${MANIFEST_DIR:-${PROJECT_DIR}/tile_manifests_512_v1}
PAIRED_DIR=${PAIRED_DIR:-${PROJECT_DIR}/paired_tiles_tiff_512_v1}
MODEL_DIR=${MODEL_DIR:-${PROJECT_DIR}/model_tiles_from_tiff_512_v1}
MODEL_LAYOUTS=0
RESUME_ARGS=()
for arg in "$@"; do
    case "${arg}" in
        --with-model-layouts) MODEL_LAYOUTS=1 ;;
        --resume) RESUME_ARGS=(--resume) ;;
        *) echo "Unknown option: ${arg}" >&2; exit 2 ;;
    esac
done
"${PYTHON}" -u "${PROJECT_DIR}/scripts/export_aligned_tiles.py" \
    --manifest-dir "${MANIFEST_DIR}" --output-dir "${PAIRED_DIR}" "${RESUME_ARGS[@]}"
if [[ "${MODEL_LAYOUTS}" -eq 1 ]]; then
    "${PYTHON}" -u "${PROJECT_DIR}/scripts/prepare_model_tile_layouts.py" \
        --paired-dir "${PAIRED_DIR}" --output-dir "${MODEL_DIR}" "${RESUME_ARGS[@]}"
fi
