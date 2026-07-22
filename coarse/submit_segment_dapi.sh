#!/bin/bash
# run_segment_dapi.sh
# SLURM job array for StarDist DAPI segmentation.
#
# Usage:
#   sbatch --array=0-29 run_segment_dapi.sh \
#       <dapi.tiff> <phase_cy9.tiff> <tiles.tsv> <out_dir> \
#       [--prob_thresh 0.5] [--nms_thresh 0.4]
#
# Example:
#   SAMPLE=GR1000241_R1b
#   sbatch --array=0-29 run_segment_dapi.sh \
#       ./fluorescence_corrected/${SAMPLE}/${SAMPLE}_Cy9_DAPI_Ex405_Em438_Stitchf_Reg.tiff \
#       ./phase_images/${SAMPLE}/${SAMPLE}_Cy9_Ex000_Em676_Stitchf_Reg.tiff \
#       tiles_${SAMPLE}.tsv \
#       ./seg_dapi_stardist/${SAMPLE}/

#SBATCH --job-name=seg_dapi
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --partition=
#SBATCH --account=
#SBATCH --time=01:00:00
#SBATCH --output=logs/seg_dapi_%A_%a.log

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
conda activate stardist
PYTHON=$YOUR_SCRATCH_SPACE/conda/envs/stardist/bin/python

export KERAS_HOME=$YOUR_PROJECT_SPACE/keras_cache

# ── Arguments ────────────────────────────────────────────────────────────────
DAPI=$1
PHASE_CY9=$2
TILES_TSV=$3
OUT_DIR=$4
shift 4

mkdir -p logs "$OUT_DIR"

echo "Array task : $SLURM_ARRAY_TASK_ID"
echo "DAPI       : $DAPI"
echo "Phase Cy9  : $PHASE_CY9"
echo "Out dir    : $OUT_DIR"

# Derive thresholds CSV path from DAPI path:
# fluorescence_corrected/<SAMPLE>/<filename> -> fluorescence_corrected/<SAMPLE>/thresholds.csv
THRESHOLDS_CSV=$(dirname "$DAPI")/thresholds.csv

$PYTHON segment_dapi_stardist.py \
    "$DAPI" \
    "$PHASE_CY9" \
    "$TILES_TSV" \
    "$SLURM_ARRAY_TASK_ID" \
    "$OUT_DIR" \
    --thresholds_csv "$THRESHOLDS_CSV" \
    "$@"
