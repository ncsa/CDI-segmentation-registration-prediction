"""Fine-tune with a greedy weight search using cell-level loss only."""
import argparse
import json
import math
import os
from pathlib import Path
from subprocess import run

from biological_objective import objective
from biological_subset import select_training

SCRIPTS = Path(__file__).resolve().parent
TOOLS = ("cellpose", "stardist", "hovernet", "cellvit")
ENV_VARS = ("MODEL_PYTHON", "CELLPOSE_PYTHON", "STARDIST_PYTHON", "TIATOOLBOX_PYTHON",
            "CELLVIT_PYTHON", "CELLVIT_WEIGHTS", "CELLVIT_POSTPROC_SCALE", "EVAL_PYTHON")


def model_command(args, script, *options, env=None):
    run([os.environ["MODEL_PYTHON"], "-u", SCRIPTS / script, *options], check=True, env=env)


def evaluate(args, split, candidate):
    render = args.output / "renders" / split / candidate.parent.name
    scores = args.output / "scores"
    env = dict(os.environ, BIO_TRAIN_MANIFEST=str(args.output / "train_subset.tsv"))
    script = "run_spaghetti.py" if args.model == "spaghetti" else "infer_turbo.py"
    extra = ["--turbo-src", args.turbo_src] if args.model == "turbo" else []
    model_command(args, script, "--paired-dir", args.paired_dir, "--config",
                  args.output / "input_config.json", "--checkpoint", candidate,
                  "--split", split, "--output", render, *extra, env=env)
    for tool in TOOLS:
        run(["bash", SCRIPTS / "reference_chain.sh", tool, args.paired_dir, split,
             render, scores, str(args.tolerance_px)], check=True, env=env)
    return objective(scores / split / candidate.parent.name)


def check_paths(args, parser):
    for name in ENV_VARS:
        if name.endswith("_PYTHON") and not os.access(os.environ[name], os.X_OK):
            parser.error(f"{name} is not executable: {os.environ[name]}")
    weights = Path(os.environ["CELLVIT_WEIGHTS"])
    if not weights.is_file() or weights.stat().st_size == 0:
        parser.error(f"CELLVIT_WEIGHTS must point to a nonempty file: {weights}")
    if os.environ["CELLVIT_POSTPROC_SCALE"] not in ("20", "40"):
        parser.error("CELLVIT_POSTPROC_SCALE must be 20 or 40")
    if args.output.exists():
        parser.error(f"Choose a fresh output directory: {args.output}")
    exports = [args.paired_dir]
    if args.input == "contrast":
        exports.append(args.paired_dir / "contrast")
    for directory in exports:
        if (directory / "INCOMPLETE").exists():
            parser.error(f"Dataset export is incomplete: {directory}")
        for name in ("COMPLETE.json", "train.tsv", "validation.tsv", "test.tsv"):
            if not (directory / name).is_file():
                parser.error(f"Dataset file does not exist: {directory / name}")
    if args.input == "contrast" and not (exports[-1] / "export_config.json").is_file():
        parser.error(f"Missing H7 export configuration: {exports[-1] / 'export_config.json'}")
    for name in ("reference_chain.sh", "biological_weights.py", "finetune_data.py",
                 "prepare_model_tile_layouts.py", "nuclei_io.py", "nuclei_cellpose.py",
                 "nuclei_stardist.py", "celltypes_hovernet.py", "celltypes_cellvit.py",
                 "score_checkpoint.py", "infer_turbo.py" if args.model == "turbo" else "run_spaghetti.py"):
        if not (SCRIPTS / name).is_file():
            parser.error(f"Missing cluster script: {SCRIPTS / name}")


def check_environment(parser, name, code, prefix=(), env=None):
    result = run([*prefix, os.environ[name], "-c", code],
                 capture_output=True, text=True, env=env)
    if result.returncode:
        parser.error(f"{name} runtime check failed (exit {result.returncode}): "
                     f"{result.stderr.strip() or result.stdout.strip()}")


def check_runtimes(args, parser):
    cellvit_env = dict(os.environ)
    source = cellvit_env.get("CELLVIT_SRC")
    if source:
        if not (Path(source) / "cellvit/models/cell_segmentation/cellvit_256.py").is_file():
            parser.error(f"CELLVIT_SRC does not contain the CellViT++ tile model: {source}")
        cellvit_env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (source, cellvit_env.get("PYTHONPATH"))))
    check_environment(parser, "EVAL_PYTHON", "from scipy.optimize import linear_sum_assignment")
    check_environment(parser, "STARDIST_PYTHON", "from stardist.models import StarDist2D")
    check_environment(parser, "TIATOOLBOX_PYTHON",
                      "from tiatoolbox.models.engine.nucleus_instance_segmentor import NucleusInstanceSegmentor")
    check_environment(parser, "CELLVIT_PYTHON",
                      "from cellvit.models.cell_segmentation.cellvit_256 import CellViT256",
                      env=cellvit_env)
    cellpose_prefix = ("env", "-u", "LD_LIBRARY_PATH", "-u", "LD_PRELOAD", "-u", "PYTHONPATH")
    cuda = "import torch; assert torch.cuda.is_available(), 'PyTorch cannot use CUDA on this node'"
    cellpose = "from cellpose.models import CellposeModel"
    model_import = "from spaghetti.inferences import Spaghetti"
    if args.model == "turbo":
        model_import = (f"import sys; sys.path.insert(0, {str(args.turbo_src.resolve())!r}); "
                        "from pix2pix_turbo import Pix2Pix_Turbo")
    model_import = f"import numpy, PIL, tifffile; {model_import}"
    if args.preflight_only:
        check_environment(parser, "MODEL_PYTHON", model_import)
        check_environment(parser, "CELLPOSE_PYTHON", cellpose, prefix=cellpose_prefix)
        return
    check_environment(parser, "MODEL_PYTHON", f"{cuda}; {model_import}")
    check_environment(parser, "CELLPOSE_PYTHON", f"{cuda}; {cellpose}", prefix=cellpose_prefix)
    check_environment(parser, "TIATOOLBOX_PYTHON", cuda)
    check_environment(parser, "CELLVIT_PYTHON", cuda, env=cellvit_env)


def search(args):
    extra = (["--initial-checkpoint", args.initial_checkpoint] if args.model == "spaghetti"
             else ["--turbo-src", args.turbo_src])
    model_command(args, "biological_weights.py", "initialize", "--model", args.model,
                  "--seed", str(args.seed), "--input", args.input, "--paired-dir",
                  args.paired_dir, "--output", args.output, *extra)
    select_training(args.paired_dir, args.train_tiles_per_specimen, args.seed,
                    args.output / "train_subset.tsv")
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings["environments"] = {key: os.environ[key] for key in ENV_VARS}
    if os.environ.get("CELLVIT_SRC"):
        settings["environments"]["CELLVIT_SRC"] = os.environ["CELLVIT_SRC"]
    (args.output / "search_config.json").write_text(json.dumps(settings, indent=2) + "\n")

    filename = "weights.ckpt" if args.model == "spaghetti" else "weights.pkl"
    parent = selected = args.output / "initial" / filename
    train = evaluate(args, "train", parent)
    validation = evaluate(args, "validation", parent)
    history = args.output / "history.jsonl"
    record(history, parent, train, validation, accepted=True)

    for index in range(1, args.proposals + 1):
        candidate = args.output / f"proposal_{index:04d}" / filename
        model_command(args, "biological_weights.py", "perturb", "--model", args.model,
                      "--parent", parent, "--scale", str(args.perturb_scale),
                      "--seed", str(args.seed + index), "--output", candidate)
        candidate_train = evaluate(args, "train", candidate)
        accepted = candidate_train["loss"] < train["loss"]
        candidate_validation = None
        if accepted:
            parent, train = candidate, candidate_train
            candidate_validation = evaluate(args, "validation", candidate)
            if candidate_validation["loss"] < validation["loss"]:
                selected, validation = candidate, candidate_validation
        record(history, candidate, candidate_train, candidate_validation, accepted)

    (args.output / "selected_checkpoint.txt").write_text(str(selected.resolve()) + "\n")
    print(f"Selected by validation cell-level loss: {selected}", flush=True)


def record(history, candidate, train, validation, accepted):
    row = dict(checkpoint=str(candidate.resolve()), train=train, validation=validation, accepted=accepted)
    with history.open("a") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(row), flush=True)


def main(model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if model is None:
        parser.add_argument("--model", choices=("spaghetti", "turbo"), required=True)
    else:
        parser.set_defaults(model=model)
    parser.add_argument("--paired-dir", type=Path, required=True)
    parser.add_argument("--input", choices=("qpi", "contrast"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--turbo-src", type=Path)
    parser.add_argument("--proposals", type=int, default=20)
    parser.add_argument("--train-tiles-per-specimen", type=int, default=8)
    parser.add_argument("--perturb-scale", type=float, default=0.01)
    parser.add_argument("--tolerance-px", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preflight-only", action="store_true",
                        help="Check paths and CPU imports without starting a run")
    args = parser.parse_args()
    if min(args.proposals, args.train_tiles_per_specimen) < 1:
        parser.error("Proposal and tile counts must be positive")
    if not 0 < args.perturb_scale < 1 or not math.isfinite(args.tolerance_px) or args.tolerance_px <= 0:
        parser.error("Give a scale between zero and one and a finite positive tolerance")
    if args.model == "spaghetti" and (not args.initial_checkpoint or not args.initial_checkpoint.is_file()):
        parser.error("SPAGHETTI requires --initial-checkpoint pointing to the original file")
    if args.model == "turbo" and (not args.turbo_src or not (args.turbo_src / "pix2pix_turbo.py").is_file()):
        parser.error("Turbo requires --turbo-src pointing to the img2img-turbo src directory")
    missing = [key for key in ENV_VARS if not os.environ.get(key)]
    if missing:
        parser.error("Set the environment variables: " + ", ".join(missing))
    check_paths(args, parser)
    check_runtimes(args, parser)
    if args.preflight_only:
        print("Preflight paths and CPU imports passed")
        return
    search(args)


if __name__ == "__main__":
    main()
