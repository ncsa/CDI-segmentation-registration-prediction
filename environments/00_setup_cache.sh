# to avoid disk quota exceeded in creating virtual environments
module load anaconda3

SCRATCH="" # put in your scratch directory here

export CONDA_PKGS_DIRS=$SCRATCH/conda/pkgs
export PIP_CACHE_DIR=$SCRATCH/cache/pip
export XDG_CACHE_HOME=$SCRATCH/cache

mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" $SCRATCH/model_cache/clip ~/.cache
[ -L ~/.cache/clip ] || rm -rf ~/.cache/clip
ln -sfn $SCRATCH/model_cache/clip ~/.cache/clip

conda config --show pkgs_dirs
ls -ld ~/.cache/clip
