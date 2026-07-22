#!/bin/bash
# run_colocalize.sh
# SLURM job array worker for co-localization (baseline or corrected).
#
# Usage (called by run_all.sh):
#   sbatch --array=0-<N-1> run_colocalize.sh \
#       <phase_cy1_seg_dir> <dapi_mask> <phase_cy1.tiff> \
#       <cd4.tiff> <cd8.tiff> <tiles_tsv> <out_dir> \
#       [--dapi_is_dir] [--label baseline|corrected]

#SBATCH --job-name=coloc
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=
#SBATCH --account=
#SBATCH --time=00:30:00
#SBATCH --output=logs/coloc_%A_%a.log

# ── Conda environment ────────────────────────────────────────────────────────
module load anaconda3
CONDA_BASE=$(conda info --base 2>/dev/null) || true
if [[ -z "$CONDA_BASE" ]]; then
    for c in $HOME/miniconda3 $HOME/anaconda3 /sw/apps/anaconda3/2024.10 /opt/conda; do
        [[ -f "$c/etc/profile.d/conda.sh" ]] && CONDA_BASE=$c && break
    done
fi
if [[ -z "$CONDA_BASE" ]]; then echo "[ERROR] conda not found"; exit 1; fi
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate palom
PYTHON=$YOUR_SCRATCH_SPACE/conda/envs/palom/bin/python

# ── Arguments ────────────────────────────────────────────────────────────────
PHASE_CY1_SEG_DIR=$1
DAPI_MASK=$2
PHASE_CY1=$3
CD4=$4
CD8=$5
TILES_TSV=$6
OUT_DIR=$7
shift 7   # remaining: --dapi_is_dir, --label

mkdir -p "$OUT_DIR"

echo "Array task : $SLURM_ARRAY_TASK_ID"
echo "Out dir    : $OUT_DIR"

$PYTHON colocalize_tiles.py \
    "$PHASE_CY1_SEG_DIR" \
    "$DAPI_MASK" \
    "$PHASE_CY1" \
    "$CD4" \
    "$CD8" \
    "$TILES_TSV" \
    "$SLURM_ARRAY_TASK_ID" \
    "$OUT_DIR" \
    "$@"
