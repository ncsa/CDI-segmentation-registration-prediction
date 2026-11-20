"""Render one paired pix2pix-Turbo checkpoint as RGB TIFFs."""
import sys

from finetune_data import inference_tiles, inference_arguments, write_predictions


def main():
    args = inference_arguments(__doc__, turbo=True).parse_args()
    import torch

    sys.path.insert(0, str(args.turbo_src.resolve()))
    from pix2pix_turbo import Pix2Pix_Turbo

    config, tiles = inference_tiles(args, "turbo")
    model = Pix2Pix_Turbo(pretrained_path=str(args.checkpoint))
    model.set_eval()
    model.eval()
    torch.manual_seed(config["seed"])
    write_predictions(args, tiles, lambda source: model(
        source.unsqueeze(0).cuda(), prompt=config["prompt"], deterministic=True)[0] / 2 + 0.5)


if __name__ == "__main__":
    main()
