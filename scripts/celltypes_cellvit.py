"""Run the built-in PanNuke type head of a CellViT256 checkpoint on native tiles."""
import argparse
import hashlib
from pathlib import Path

from nuclei_io import arguments, finish, images, records, rgb, write_tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--postproc-scale", type=int, choices=(20, 40), required=True,
                        help="CellViT postprocessing setting, not a physical calibration")
    args = parser.parse_args()

    import torch
    from cellvit.models.cell_segmentation.cellvit_256 import CellViT256
    from cellvit.utils.tools import unflatten_dict
    from torchvision.transforms import Compose, Normalize, ToTensor

    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if checkpoint["arch"] != "CellViT256":
        raise ValueError("Use a CellViT256 PanNuke checkpoint")
    config = unflatten_dict(checkpoint["config"], ".")
    model = CellViT256(model256_path=None,
                      num_nuclei_classes=config["data"]["num_nuclei_classes"],
                      num_tissue_classes=config["data"]["num_tissue_classes"],
                      regression_loss=config["model"].get("regression_loss", False))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(args.device).eval()
    normalization = config["transformations"].get("normalize", {})
    transform = Compose([ToTensor(), Normalize(normalization.get("mean", [0.5] * 3),
                                               normalization.get("std", [0.5] * 3))])
    args.output.mkdir(parents=True)
    with torch.inference_mode():
        for count, (tile, path, size) in enumerate(images(args), 1):
            prediction = model(transform(rgb(path, size)).unsqueeze(0).to(args.device))
            for key in ("nuclei_binary_map", "nuclei_type_map"):
                prediction[key] = prediction[key].softmax(dim=1)
            labels, instances = model.calculate_instance_map(prediction, magnification=args.postproc_scale)
            if tuple(labels.shape) != (1, size, size):
                raise ValueError("CellViT changed the tile grid")
            write_tile(args.output, tile, records(instances[0]))
    digest = hashlib.sha256()
    with args.weights.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    finish(args, "cellvit", count, model_sha256=digest.hexdigest(), postproc_scale=args.postproc_scale)


if __name__ == "__main__":
    main()
