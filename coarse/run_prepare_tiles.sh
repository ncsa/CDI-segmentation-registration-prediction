#!/bin/bash
# run_prepare_tiles.sh
# Single SLURM job to compute tile coordinates and write the parameter TSV.
# Run this first, then use the output TSV for the job arrays.
#
# Usage:
#   sbatch run_prepare_tiles.sh <image.tiff> <out_tsv> [--tile_size 2048]
#
# Example:
#   SAMPLE=GR1000241_R1b
#   sbatch run_prepare_tiles.sh \
#       ./fluorescence_images/${SAMPLE}/${SAMPLE}_Cy9_DAPI_Ex405_Em438_Stitchf_Reg.tiff \
#       tiles_${SAMPLE}.tsv
#
# After this job finishes:
#   N_TILES=$(( $(wc -l < tiles_${SAMPLE}.tsv) - 1 ))
#   sbatch --array=0-$(( N_TILES - 1 )) run_segment.sh ...

#SBATCH --job-name=prep_tiles
#SBATCH --cpus-per-task=16
#SBATCH --tasks-per-node=1
#SBATCH --mem=16G
#SBATCH --account=
#SBATCH --partition=
#SBATCH --time=00:05:00
#SBATCH --output=logs/prep_tiles_%j.log

# ── Conda environment ────────────────────────────────────────────────────────
module load anaconda3

CONDA_BASE=$(conda info --base 2>/dev/null) || true
if [[ -z "$CONDA_BASE" ]]; then
    for candidate in \
        "$HOME/miniconda3" "$HOME/anaconda3" \
        "/sw/apps/anaconda3/2024.10" \
        "/opt/conda" "/usr/local/anaconda3"
    do
        if [[ -f "$candidate/etc/profile.d/conda.sh" ]]; then
            CONDA_BASE="$candidate"
            break
        fi
    done
fi

if [[ -z "$CONDA_BASE" ]]; then
    echo "[ERROR] Cannot find conda installation."
    exit 1
fi

source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate palom
PYTHON=$YOUR_SCRATCH_SPACE/conda/envs/palom/bin/python 

# ── Arguments ────────────────────────────────────────────────────────────────
IMAGE=$1
OUT_TSV=$2
shift 2

mkdir -p logs

echo "Image   : $IMAGE"
echo "Out TSV : $OUT_TSV"

$PYTHON prepare_tiles.py "$IMAGE" --out "$OUT_TSV" "$@"

# Print N_TILES so it's visible in the log
N_TILES=$(( $(wc -l < "$OUT_TSV") - 1 ))
echo ""
echo "N_TILES=$N_TILES"
echo "Next step:"
echo "  sbatch --array=0-$(( N_TILES - 1 )) run_segment.sh $OUT_TSV <image> <out_dir> [--model ...] [--diameter ...] [--min_size ...]"
