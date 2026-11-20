#!/usr/bin/env bash
# Read-only cluster inventory. Run after exporting the cache variables.
set -eu

: "${PROJECT_DIR:?Export PROJECT_DIR first}"
ENVS=${FINETUNE_ENVS:-/scratch/wge2/conda/envs}
DATA="$PROJECT_DIR/paired_tiles_tiff_512_v1"

check_file() {
    if [[ -r "$1" ]]; then printf 'FOUND   %s\n' "$1"
    else printf 'MISSING %s\n' "$1"; fi
}

for env in eval spaghetti turbo cellpose stardist tiatoolbox cellvit; do
    path="$ENVS/$env/bin/python"
    if [[ -x "$path" ]]; then printf 'FOUND   %s\n' "$path"
    else printf 'MISSING executable %s\n' "$path"; fi
done

for dir in "$DATA" "$DATA/contrast"; do
    for file in COMPLETE.json train.tsv validation.tsv test.tsv; do
        check_file "$dir/$file"
    done
    if [[ -e "$dir/INCOMPLETE" ]]; then printf 'INCOMPLETE export: %s\n' "$dir"; fi
done
check_file /scratch/wge2/model_cache/spaghetti/spaghetti_checkpoint.ckpt

printf '\nTurbo source candidates (use the parent directory as TURBO_SRC):\n'
find "$PROJECT_DIR" -maxdepth 5 \( -type f -o -type l \) -name pix2pix_turbo.py -print
if [[ -n "${HF_HOME:-}" ]]; then
    printf '\nSD-Turbo cache snapshots (presence alone does not verify all components):\n'
    snapshots="$HF_HOME/hub/models--stabilityai--sd-turbo/snapshots"
    if [[ -d "$snapshots" ]]; then find "$snapshots" -mindepth 1 -maxdepth 1 -type d -print
    else printf 'MISSING %s\n' "$snapshots"; fi
fi

printf '\nCellViT checkpoint candidates (names alone do not establish compatibility):\n'
if [[ -d "${CELLVIT_CACHE:-}" ]]; then
    find "$CELLVIT_CACHE" -maxdepth 5 \( -type f -o -type l \) \
        \( -name '*.pth' -o -name '*.pt' -o -name '*.ckpt' \) -print
fi
if [[ -x "$ENVS/cellvit/bin/python" ]]; then
    if "$ENVS/cellvit/bin/python" -c 'from cellvit.models.cell_segmentation.cellvit_256 import CellViT256'; then
        printf 'CellViT256 import OK\n'
    else
        printf 'CellViT256 import failed in the current environment. Resolve this before choosing a download.\n'
    fi
fi
