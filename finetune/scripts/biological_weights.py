"""Initialize or perturb model weights in the corresponding GPU environment."""
import argparse
from pathlib import Path
import shutil
import sys

from finetune_data import configure_run, data_arguments

PROMPT = "H&E stained histology tissue"


def initialize(args):
    if args.model == "spaghetti":
        if args.initial_checkpoint is None or not args.initial_checkpoint.is_file():
            raise ValueError("SPAGHETTI requires the original checkpoint")
    elif args.turbo_src is None:
        raise ValueError("Turbo requires --turbo-src")

    configure_run(args, model=args.model, seed=args.seed, prompt=PROMPT,
                  objective="cell_level_search")
    destination = args.output / "initial"
    destination.mkdir()
    if args.model == "spaghetti":
        shutil.copyfile(args.initial_checkpoint, destination / "weights.ckpt")
    else:
        import torch

        sys.path.insert(0, str(args.turbo_src.resolve()))
        from pix2pix_turbo import Pix2Pix_Turbo

        torch.manual_seed(args.seed)
        Pix2Pix_Turbo().save_model(destination / "weights.pkl")


def perturb(args):
    import math
    import torch

    if not math.isfinite(args.scale) or not 0 < args.scale < 1:
        raise ValueError("Perturbation scale must be between zero and one")
    state = torch.load(args.parent, map_location="cpu", weights_only=True)
    if args.model == "spaghetti":
        weights = state["state_dict"]
        layers = [key for key, value in weights.items()
                  if key.startswith("G_AB.") and key.endswith(".weight") and value.ndim == 4]
        if not layers:
            raise ValueError("Checkpoint has no SPAGHETTI forward generator convolution")
        keys = layers[-1:]
    else:
        weights = state["state_dict_unet"]
        keys = [key for key in weights if "lora_B" in key or key.startswith("conv_in.")]
        if not any("lora_B" in key for key in keys) or not any(key.startswith("conv_in.") for key in keys):
            raise ValueError("Expected Turbo U-Net LoRA and conv_in checkpoint tensors")

    rng = torch.Generator().manual_seed(args.seed)
    for key in keys:
        value = weights[key]
        rms = value.float().square().mean().sqrt().item()
        noise = torch.randn(value.shape, generator=rng) * (args.scale * max(rms, 0.01))
        weights[key] = (value.float() + noise).to(value.dtype)
    args.output.parent.mkdir(parents=True)
    torch.save(state, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("initialize")
    data_arguments(init)
    init.add_argument("--initial-checkpoint", type=Path)
    init.add_argument("--turbo-src", type=Path)
    proposal = commands.add_parser("perturb")
    proposal.add_argument("--parent", type=Path, required=True)
    proposal.add_argument("--scale", type=float, required=True)
    for command in (init, proposal):
        command.add_argument("--model", choices=("spaghetti", "turbo"), required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    (initialize if args.command == "initialize" else perturb)(args)


if __name__ == "__main__":
    main()
