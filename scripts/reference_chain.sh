#!/usr/bin/env bash
# Evaluate one rendered checkpoint with one independently activated nucleus tool.
set -euo pipefail

if [[ $# != 6 ]]; then
    echo "Usage: reference_chain.sh TOOL PAIRED_DIR SPLIT VIRTUAL_DIR SCORE_ROOT TOLERANCE_PX" >&2
    exit 2
fi
tool=$1
paired_dir=$2
split=$3
virtual_dir=$4
score_root=$5
tolerance=$6
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
checkpoint_id=$(basename -- "$virtual_dir")
mkdir -p "$score_root"

tool_options=()
launcher=()
case "$tool" in
    cellpose)
        PYTHON=${CELLPOSE_PYTHON:?Set CELLPOSE_PYTHON}
        launcher=(env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONPATH)
        adapter=nuclei_cellpose.py
        ;;
    stardist)
        PYTHON=${STARDIST_PYTHON:?Set STARDIST_PYTHON}
        launcher=(env CUDA_VISIBLE_DEVICES=-1 PYTHONFAULTHANDLER=1)
        adapter=nuclei_stardist.py
        ;;
    hovernet)
        PYTHON=${TIATOOLBOX_PYTHON:?Set TIATOOLBOX_PYTHON}
        adapter=celltypes_hovernet.py
        ;;
    cellvit)
        PYTHON=${CELLVIT_PYTHON:?Set CELLVIT_PYTHON}
        if [[ -n "${CELLVIT_SRC:-}" ]]; then
            launcher=(env "PYTHONPATH=$CELLVIT_SRC${PYTHONPATH:+:$PYTHONPATH}")
        fi
        adapter=celltypes_cellvit.py
        tool_options=(--weights "${CELLVIT_WEIGHTS:?Set CELLVIT_WEIGHTS}"
                      --postproc-scale "${CELLVIT_POSTPROC_SCALE:?Set CELLVIT_POSTPROC_SCALE}")
        ;;
    *)
        echo "Unknown tool: $tool" >&2
        exit 2
        ;;
esac

real="$score_root/$split/real/$tool"
virtual="$score_root/$split/$checkpoint_id/$tool"
common=(--paired-dir "$paired_dir" --split "$split")
if [[ ! -f "$real/COMPLETE.json" ]]; then
    ${launcher[@]+"${launcher[@]}"} "$PYTHON" "$scripts/$adapter" "${common[@]}" ${tool_options[@]+"${tool_options[@]}"} --output "$real"
fi
if [[ ! -f "$virtual/COMPLETE.json" ]]; then
    ${launcher[@]+"${launcher[@]}"} "$PYTHON" "$scripts/$adapter" "${common[@]}" ${tool_options[@]+"${tool_options[@]}"} \
        --virtual-dir "$virtual_dir" --output "$virtual"
fi
manifest="$paired_dir/$split.tsv"
if [[ "$split" == train && -n "${BIO_TRAIN_MANIFEST:-}" ]]; then
    manifest=$BIO_TRAIN_MANIFEST
fi
PYTHON=${EVAL_PYTHON:?Set EVAL_PYTHON}
"$PYTHON" "$scripts/score_checkpoint.py" --manifest "$manifest" \
    --real "$real" --virtual "$virtual" --checkpoint-id "$checkpoint_id" \
    --tolerance-px "$tolerance" --output "$virtual/score.json"
