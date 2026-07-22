#!/bin/bash
# run_palom.sh
# SLURM job for palom Cy9->Cy1 registration and DAPI mask correction.
#
# Usage (called by run_all.sh):
#   sbatch run_palom.sh <phase_cy1> <phase_cy9> <dapi_seg_dir> <out_dir>

#SBATCH --job-name=palom_corr
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/palom_corr_%j.log
#SBATCH --account=
#SBATCH --partition=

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

PHASE_CY1=$1
PHASE_CY9=$2
DAPI_SEG_DIR=$3
OUT_DIR=$4

mkdir -p "$OUT_DIR"

$PYTHON palom_cy9_to_cy1.py \
    "$PHASE_CY1" \
    "$PHASE_CY9" \
    "$DAPI_SEG_DIR" \
    "$OUT_DIR"
