# Rebuild the fine-tuning environments

The cluster inventory found the numerical QPI and H7 datasets, the original SPAGHETTI checkpoint, the Turbo source checkout, and an SD-Turbo cache snapshot. Reuse those files. Five interpreter paths were missing. Check for installations elsewhere before rebuilding. Run each section separately on the cluster, using your usual Conda initialization and the existing cache exports. Run GPU smoke tests on an allocated GPU node.

## 0. Check for existing environments

```bash
ENVS=/scratch/wge2/conda/envs
export TURBO_SRC="$PROJECT_DIR/img2img-turbo/src"
export ORIGINAL_SPAGHETTI=/scratch/wge2/model_cache/spaghetti/spaghetti_checkpoint.ckpt
conda env list
ls -ld "$ENVS"/{turbo,cellpose,stardist,tiatoolbox,cellvit} 2>/dev/null
ls -l "$TURBO_SRC/pix2pix_turbo.py" "$ORIGINAL_SPAGHETTI"
```

If another prefix contains a working interpreter, use its absolute path in the job. If a prefix exists with incomplete files, use a fresh prefix such as `"$ENVS/turbo-rebuild"` in that section and export its interpreter path. Run `conda list -p PREFIX --explicit` or inspect any saved environment YAML before rebuilding if you have an older working specification.

## 1. Turbo

The job uses the upstream model class directly. Install its dependencies with this starting set, which retains the recorded PyTorch and Diffusers versions and uses the upstream Transformers pin. The CUDA 11.8 wheel requires a compatible NVIDIA driver on the GPU node. [Upstream environment](https://github.com/GaParmar/img2img-turbo/blob/main/environment.yaml) · [PyTorch wheel versions](https://pytorch.org/get-started/previous-versions/)

```bash
P="$ENVS/turbo"
conda create -y -p "$P" python=3.10 pip
export TURBO_PYTHON="$P/bin/python"
"$TURBO_PYTHON" -m pip install torch==2.0.1 torchvision==0.15.2 \
    --index-url https://download.pytorch.org/whl/cu118
"$TURBO_PYTHON" -m pip install 'numpy<2' pillow tifffile tqdm requests \
    diffusers==0.25.1 transformers==4.35.2 huggingface-hub==0.25.2 \
    peft==0.7.1 accelerate==0.25.0 safetensors
"$TURBO_PYTHON" -m pip check
PYTHONPATH="$TURBO_SRC${PYTHONPATH:+:$PYTHONPATH}" "$TURBO_PYTHON" \
    -c 'from pix2pix_turbo import Pix2Pix_Turbo; print("Turbo import OK")'
```

On the GPU node, test the cache with the same constructor the trainer uses:

```bash
HF_HUB_OFFLINE=1 PYTHONPATH="$TURBO_SRC${PYTHONPATH:+:$PYTHONPATH}" "$TURBO_PYTHON" \
    -c 'import torch; assert torch.cuda.is_available(); from pix2pix_turbo import Pix2Pix_Turbo; Pix2Pix_Turbo(); print("SD-Turbo cache and CUDA OK")'
```

If the error identifies a missing Hugging Face file, rerun the constructor with `HF_HUB_OFFLINE=0` on a network-enabled compute node. The loader fetches missing components into `HF_HOME`. The confirmed checkout supplies the source and the trainer initializes its adapters locally. [SD-Turbo model files](https://huggingface.co/stabilityai/sd-turbo/tree/main)

## 2. Cellpose CPSAM

This restores a Cellpose 4 release with the `cpsam` model requested by the adapter. The constructor populates the configured Cellpose cache when the weight is missing. [Cellpose 4.0.8](https://pypi.org/project/cellpose/4.0.8/) · [Model cache](https://github.com/MouseLand/cellpose/blob/main/docs/installation.rst)

```bash
P="$ENVS/cellpose"
conda create -y -p "$P" python=3.11 pip
export CELLPOSE_PYTHON="$P/bin/python"
"$CELLPOSE_PYTHON" -m pip install torch==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121
"$CELLPOSE_PYTHON" -m pip install cellpose==4.0.8 scikit-image tifffile
"$CELLPOSE_PYTHON" -m pip check
```

GPU node:

```bash
"$CELLPOSE_PYTHON" -c 'import torch; assert torch.cuda.is_available(); from cellpose.models import CellposeModel; CellposeModel(gpu=True, pretrained_model="cpsam"); print("CPSAM loaded")'
```

## 3. StarDist H&E

Start with the CPU build of the recorded TensorFlow version. This keeps StarDist independent of GPU CUDA libraries while the rest of the job uses CUDA. If StarDist becomes a runtime bottleneck, use a separate GPU build with the matching TensorFlow CUDA requirements. [TensorFlow installation](https://www.tensorflow.org/install/pip) · [StarDist pretrained models](https://github.com/stardist/stardist#pretrained-models)

```bash
P="$ENVS/stardist"
conda create -y -p "$P" python=3.10 pip
export STARDIST_PYTHON="$P/bin/python"
"$STARDIST_PYTHON" -m pip install 'numpy<2' tensorflow-cpu==2.15.1 \
    stardist==0.9.1 scikit-image tifffile
"$STARDIST_PYTHON" -m pip check
"$STARDIST_PYTHON" -c 'from stardist.models import StarDist2D; StarDist2D.from_pretrained("2D_versatile_he"); print("StarDist H&E loaded")'
```

The last command loads the cached model or downloads the named H&E model via its normal loader.

## 4. TIAToolbox and HoVer-Net CoNSeP

The adapter uses the 1.6 `NucleusInstanceSegmentor.predict` API. Install OpenSlide and OpenJPEG in the same prefix and use the matching PyTorch/torchvision CUDA wheels. [TIAToolbox 1.6 tile example](https://tia-toolbox.readthedocs.io/en/v1.6.0/_notebooks/jnb/08-nucleus-instance-segmentation.html) · [PyTorch wheel versions](https://pytorch.org/get-started/previous-versions/)

```bash
P="$ENVS/tiatoolbox"
conda create -y -p "$P" -c conda-forge python=3.10 pip openslide openjpeg
export TIATOOLBOX_PYTHON="$P/bin/python"
"$TIATOOLBOX_PYTHON" -m pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu121
"$TIATOOLBOX_PYTHON" -m pip install tiatoolbox==1.6.0 'numpy<2'
"$TIATOOLBOX_PYTHON" -m pip check
ls -ld "$HOME/.tiatoolbox"
"$TIATOOLBOX_PYTHON" -c 'from tiatoolbox.models.engine.nucleus_instance_segmentor import NucleusInstanceSegmentor; NucleusInstanceSegmentor(pretrained_model="hovernet_original-consep", batch_size=1); print("HoVer-Net CoNSeP loaded")'
```

The previous setup records `~/.tiatoolbox` pointing to scratch. If the import reports a missing `libopenslide`, activate the prefix and retry. If only the activated shell can find the library, provide the needed library path in the Slurm job. If model initialization fails during download, capture the URL or traceback so the missing 1.6 asset can be identified precisely.

## 5. CellViT++ native tile adapter

This is the one branch that needs both source and a full checkpoint if neither is present. Rebuild against the **CellViT++ checkout** because the adapter imports its native-tile `CellViT256` model. The earlier CellViT-Inference CLI package was a separate interface. The upstream environment and CUDA wheel versions below come from the CellViT++ installation instructions. [CellViT++ installation and checkpoint folder](https://github.com/TIO-IKIM/CellViT-plus-plus#installation)

```bash
export CELLVIT_SRC="$PROJECT_DIR/CellViT-plus-plus"
if [[ ! -d "$CELLVIT_SRC" ]]; then
    git clone https://github.com/TIO-IKIM/CellViT-plus-plus.git "$CELLVIT_SRC"
fi
git -C "$CELLVIT_SRC" rev-parse HEAD
P="$ENVS/cellvit"
conda env create -p "$P" -f "$CELLVIT_SRC/environment_verbose.yaml"
export CELLVIT_PYTHON="$P/bin/python"
"$CELLVIT_PYTHON" -m pip install -r "$CELLVIT_SRC/requirements.txt" tifffile
"$CELLVIT_PYTHON" -m pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 \
    --index-url https://download.pytorch.org/whl/cu121
"$CELLVIT_PYTHON" -m pip check
export PYTHONPATH="$CELLVIT_SRC${PYTHONPATH:+:$PYTHONPATH}"
"$CELLVIT_PYTHON" -c 'from cellvit.models.cell_segmentation.cellvit_256 import CellViT256; print("CellViT tile API OK")'
```

Export `PYTHONPATH` in the Slurm job too. Download the full **`CellViT-256-x40-AMP.pth`** from the CellViT++ README's Model Checkpoints folder and put it at the path below. The filename is the one used in the upstream example. Check the file against the adapter's expected architecture after download. [Official checkpoint folder link](https://github.com/TIO-IKIM/CellViT-plus-plus#model-checkpoints)

```bash
mkdir -p "$CELLVIT_CACHE"
export CELLVIT_WEIGHTS="$CELLVIT_CACHE/CellViT-256-x40-AMP.pth"
export CELLVIT_POSTPROC_SCALE=40
test -s "$CELLVIT_WEIGHTS"
"$CELLVIT_PYTHON" -c 'import os, torch; c=torch.load(os.environ["CELLVIT_WEIGHTS"], map_location="cpu", weights_only=True); assert c["arch"] == "CellViT256"; assert {"config", "model_state_dict"} <= c.keys(); print("CellViT checkpoint format OK")'
```

## 6. Check the two interpreters that already exist

```bash
export EVAL_PYTHON="$ENVS/eval/bin/python"
export SPAGHETTI_PYTHON="$ENVS/spaghetti/bin/python"
"$EVAL_PYTHON" -c 'import numpy, scipy; print("Evaluation imports OK")'
"$SPAGHETTI_PYTHON" -c 'import torch, tifffile, PIL; from spaghetti.inferences import Spaghetti; print("SPAGHETTI imports OK")'
```

If either check fails due to a broken environment, create a separate prefix and update the job path. For SPAGHETTI the distribution name is `pcm-spaghetti`. The documented checkpoint is already on disk. [Official SPAGHETTI installation](https://github.com/schwartzlab-methods/spaghetti#installation)

```bash
conda create -y -p "$ENVS/eval-rebuild" python=3.11 pip
export EVAL_PYTHON="$ENVS/eval-rebuild/bin/python"
"$EVAL_PYTHON" -m pip install numpy scipy

conda create -y -p "$ENVS/spaghetti-rebuild" python=3.10 pip
export SPAGHETTI_PYTHON="$ENVS/spaghetti-rebuild/bin/python"
"$SPAGHETTI_PYTHON" -m pip install torch==2.4.1 torchvision==0.19.1 \
    --index-url https://download.pytorch.org/whl/cu121
"$SPAGHETTI_PYTHON" -m pip install pcm-spaghetti==1.2.2 tifffile
```

Re-run the import checks after any repair. Set `MODEL_PYTHON="$SPAGHETTI_PYTHON"` or `MODEL_PYTHON="$TURBO_PYTHON"` for the corresponding job. Use the actual interpreter paths in [the run guide](FINETUNING_RUN.md), then run the one-proposal pilot to verify inference and scoring together. Package installation, checkpoint loading, and CUDA compatibility still need to be verified on the cluster.
