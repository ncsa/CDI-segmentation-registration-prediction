"""Read the existing specimen splits and model inputs directly from TIFF."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from biological_subset import evaluation_manifest
from prepare_model_tile_layouts import inspect, rows, source_path, training_limits


def data_arguments(parser):
    parser.add_argument("--paired-dir", type=Path, required=True)
    parser.add_argument("--input", choices=("qpi", "contrast"), required=True)


def manifest(root, split, kind):
    if not (root / "COMPLETE.json").is_file() or (root / "INCOMPLETE").exists():
        raise ValueError("Canonical TIFF export is incomplete")
    canonical = list(rows(root, split))
    if kind == "contrast":
        contrast = root / "contrast"
        if not (contrast / "COMPLETE.json").is_file() or (contrast / "INCOMPLETE").exists():
            raise ValueError("H7 contrast export is incomplete")
        converted = list(rows(contrast, split))
        original = [{k: v for k, v in row.items() if k != "contrast_path"} for row in converted]
        if canonical != original:
            raise ValueError("Contrast and canonical manifests differ")
        canonical = converted
    if not canonical:
        raise ValueError(f"Empty split: {split}")
    return canonical


class Tiles:
    def __init__(self, root, split, kind, limits=None):
        self.root = root
        self.kind = kind
        self.limits = limits
        self.rows = manifest(root, split, kind)
        subset = evaluation_manifest(root, split)
        if subset != root / f"{split}.tsv":
            originals = {row["tile_id"]: row for row in self.rows}
            with subset.open(newline="") as handle:
                selected = list(csv.DictReader(handle, delimiter="\t"))
            if not selected or len({row["tile_id"] for row in selected}) != len(selected):
                raise ValueError("Invalid training subset")
            self.rows = [originals[row["tile_id"]] for row in selected]
            if any({k: v for k, v in original.items() if k != "contrast_path"} != row
                   for original, row in zip(self.rows, selected)):
                raise ValueError("Training subset differs from canonical training rows")

    def __len__(self):
        return len(self.rows)

    def source(self, row):
        import numpy as np
        import tifffile
        import torch

        n = int(row["tile_size"])
        image = tifffile.imread(source_path(self.root, row[f"{self.kind}_path"]))
        if self.kind == "qpi":
            if image.shape != (n, n) or not np.isfinite(image).all():
                raise ValueError(f"Invalid QPI tile: {row['tile_id']}")
            lo, hi = self.limits["low"], self.limits["high"]
            normalized = np.clip((image.astype(np.float64) - lo) / (hi - lo), 0, 1)
            return torch.from_numpy(normalized.astype(np.float32)).unsqueeze(0).repeat(3, 1, 1)
        if image.shape != (n, n, 3) or image.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"Invalid H7 tile: {row['tile_id']}")
        return torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1) / np.iinfo(image.dtype).max


def configure_run(args, **settings):
    inventory = inspect(args.paired_dir)
    counts = inventory["counts"]
    for split in ("train", "validation"):
        manifest(args.paired_dir, split, args.input)
    limits = None
    if args.input == "qpi":
        limits = training_limits(args.paired_dir, counts["train"], max(1_000_000, counts["train"]), 1, 99)
    args.output.mkdir(parents=True)
    config = dict(model_input=args.input, limits=limits,
                  manifest_sha256=inventory["manifest_sha256"], **settings)
    if args.input == "contrast":
        config["contrast_encoding"] = json.loads(
            (args.paired_dir / "contrast" / "export_config.json").read_text())
    (args.output / "input_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return limits


def inference_arguments(description, turbo=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--paired-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    if turbo:
        parser.add_argument("--turbo-src", type=Path, required=True)
    return parser


def inference_tiles(args, model):
    config = json.loads(args.config.read_text())
    manifest_path = args.paired_dir / f"{args.split}.tsv"
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if config["model"] != model or config["manifest_sha256"][args.split] != digest:
        raise ValueError("Run configuration does not match model or evaluation manifest")
    if config["model_input"] == "contrast":
        current = json.loads((args.paired_dir / "contrast" / "export_config.json").read_text())
        if current != config["contrast_encoding"]:
            raise ValueError("H7 encoding changed since training")
    return config, Tiles(args.paired_dir, args.split, config["model_input"], config["limits"])


def write_predictions(args, tiles, predict):
    import numpy as np
    import tifffile
    import torch

    args.output.mkdir(parents=True)
    with torch.inference_mode():
        for row in tiles.rows:
            prediction = predict(tiles.source(row)).detach().float().cpu()
            n = int(row["tile_size"])
            if prediction.shape != (3, n, n) or not torch.isfinite(prediction).all():
                raise ValueError(f"Invalid prediction for {row['tile_id']}")
            rgb = prediction.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
            tifffile.imwrite(args.output / f"{row['tile_id']}.tif", np.ascontiguousarray(rgb), photometric="rgb")
    (args.output / "COMPLETE.json").write_text(json.dumps({
        "split": args.split, "checkpoint": str(args.checkpoint.resolve()),
        "config": str(args.config.resolve()), "tiles": len(tiles),
    }) + "\n")
