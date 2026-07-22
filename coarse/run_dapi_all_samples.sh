#!/bin/bash
# run_dapi_all_samples.sh
#
# Usage:
#   bash run_dapi_all_samples.sh prepare
#   bash run_dapi_all_samples.sh segment   (after prepare finishes)

set -e

### the data are put in two directories:
### fluorescence_corrected: the phase images - original QPI images
### phase_images: the fluorescence images - filtered with ImageJ filtering algorithms 

### fill in account, partition, and directory that contains the data here
ACCOUNT=
PARTITION=
PROJECT=


FLUOR_CORRECTED=${PROJECT}/fluorescence_corrected
PHASE_BASE=${PROJECT}/phase_images
OUT_BASE=${PROJECT}/seg_dapi_stardist_v2

SAMPLES=(
    GR1000241_R1b
    GR1000394_I1
    GR1000407_H1
    GR1000411_H2
    GR1000415_R2
    GR1000416_R3b
    GR1000426_I2
    GR1001677_I3c2
    NS110_H3
)



SBATCH="sbatch --account=${ACCOUNT} --partition=${PARTITION} --parsable"
mkdir -p logs

# Auto-detect file matching pattern in a directory
# Usage: find_file <dir> <pattern1> <pattern2> ...
# Returns first file matching ALL patterns (case-insensitive glob)
find_file() {
    local dir=$1; shift
    local result=""
    for f in "$dir"/*.tiff "$dir"/*.tif; do
        [[ -f "$f" ]] || continue
        local match=1
        for pattern in "$@"; do
            [[ "$f" == *"$pattern"* ]] || { match=0; break; }
        done
        [[ $match -eq 1 ]] && { result="$f"; break; }
    done
    echo "$result"
}

MODE=${1:-"help"}

# ── STEP 1: prepare tiles ─────────────────────────────────────────────────────
if [[ "$MODE" == "prepare" ]]; then
    echo "Submitting prepare_tiles for all samples..."
    for SAMPLE in "${SAMPLES[@]}"; do
        # Auto-detect DAPI file: Cy9 + DAPI + Em438
        DAPI=$(find_file "${FLUOR_CORRECTED}/${SAMPLE}" "Cy9" "DAPI" "Em438")
        TILES_TSV=${PROJECT}/tiles_${SAMPLE}.tsv

        if [[ -z "$DAPI" ]]; then
            echo "  WARNING: DAPI not found for ${SAMPLE} — skipping"
            continue
        fi

        JOB=$(${SBATCH} \
            --job-name=prep_${SAMPLE} \
            --cpus-per-task=16 --mem=4G --time=00:05:00 \
            --output=logs/prep_${SAMPLE}_%j.log \
            --error=logs/prep_${SAMPLE}_%j.err \
            ${PROJECT}/run_prepare_tiles.sh "$DAPI" "$TILES_TSV")
        echo "  ${SAMPLE}: job ${JOB}"
        echo "    DAPI : $(basename $DAPI)"
        echo "    TSV  : ${TILES_TSV}"
    done
    echo ""
    echo "Wait for all prep jobs to finish, then run:"
    echo "  bash run_dapi_all_samples.sh segment"

# ── STEP 2: submit segmentation arrays ───────────────────────────────────────
elif [[ "$MODE" == "segment" ]]; then
    echo "Submitting DAPI segmentation arrays..."
    for SAMPLE in "${SAMPLES[@]}"; do
        TILES_TSV=${PROJECT}/tiles_${SAMPLE}.tsv
        OUT_DIR=${OUT_BASE}/${SAMPLE}

        # Auto-detect DAPI: Cy9 + DAPI + Em438
        DAPI=$(find_file "${FLUOR_CORRECTED}/${SAMPLE}" "Cy9" "DAPI" "Em438")
        # Auto-detect phase Cy9: Cy9 + Ex000 + Em676
        PHASE_CY9=$(find_file "${PHASE_BASE}/${SAMPLE}" "Cy9" "Ex000" "Em676")

        if [[ ! -f "$TILES_TSV" ]]; then
            echo "  WARNING: TSV missing for ${SAMPLE} — run prepare first"
            continue
        fi
        if [[ -z "$DAPI" ]]; then
            echo "  WARNING: DAPI not found for ${SAMPLE} — skipping"
            continue
        fi
        if [[ -z "$PHASE_CY9" ]]; then
            echo "  WARNING: Phase Cy9 not found for ${SAMPLE} — skipping"
            continue
        fi

        N_TILES=$(( $(wc -l < "$TILES_TSV") - 1 ))
        MAX_IDX=$(( N_TILES - 1 ))
        mkdir -p "$OUT_DIR"

        echo "  ${SAMPLE}: N_TILES=${N_TILES}"
        echo "    DAPI     : $(basename $DAPI)"
        echo "    Phase Cy9: $(basename $PHASE_CY9)"

        JOB=$(${SBATCH} \
            --job-name=dapi_${SAMPLE} \
            --array=0-${MAX_IDX} \
            --cpus-per-task=16 --mem=16G --time=01:00:00 \
            --output=logs/dapi_${SAMPLE}_%A_%a.log \
            --error=logs/dapi_${SAMPLE}_%A_%a.err \
            ${PROJECT}/submit_segment_dapi_v2.sh \
                "$DAPI" \
                "$PHASE_CY9" \
                "$TILES_TSV" \
                "$OUT_DIR" \
                --prob_thresh 0.3 \
                --phase_mask_thresh 25)
        echo "    job: ${JOB}"
        echo ""
    done

else
    echo "Usage: bash run_dapi_all_samples.sh prepare|segment"
fi
