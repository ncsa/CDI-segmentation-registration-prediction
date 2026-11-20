"""Exchange per-tile nuclei between isolated package environments."""
import csv
import json
from pathlib import Path

from biological_subset import evaluation_manifest


def arguments(parser):
    parser.add_argument("--paired-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--virtual-dir", type=Path, help="Omit to analyze real H&E")
    parser.add_argument("--output", type=Path, required=True)


def images(args):
    root = args.paired_dir.resolve()
    if not (root / "COMPLETE.json").is_file() or (root / "INCOMPLETE").exists():
        raise ValueError("Canonical TIFF export is incomplete")
    with evaluation_manifest(root, args.split).open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError("Empty evaluation manifest")
    if args.virtual_dir:
        info = json.loads((args.virtual_dir / "COMPLETE.json").read_text())
        if info["split"] != args.split or info["tiles"] != len(rows):
            raise ValueError("Prediction export does not match evaluation split")
    for row in rows:
        tile = row["tile_id"]
        path = args.virtual_dir / f"{tile}.tif" if args.virtual_dir else root / row["he_path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        yield tile, path.resolve(), int(row["tile_size"])


def rgb(path, size):
    import numpy as np
    import tifffile

    image = tifffile.imread(path)
    if image.shape != (size, size, 3) or image.dtype != np.uint8:
        raise ValueError(f"Expected native-grid uint8 RGB: {path}")
    return image


def records(instances):
    import numpy as np

    return [dict(x=float(cell["centroid"][0]), y=float(cell["centroid"][1]),
                 type=int(cell["type"]), contour=np.asarray(cell["contour"]).tolist())
            for cell in instances.values() if cell["type"] is not None]


def features(labels, image):
    import numpy as np
    from skimage.color import rgb2hed
    from skimage.measure import regionprops

    if labels.shape != image.shape[:2]:
        raise ValueError("Label grid does not match H&E")
    hematoxylin = rgb2hed(image)[..., 0]
    result = []
    for nucleus in regionprops(labels, intensity_image=hematoxylin):
        y, x = nucleus.centroid
        mask = nucleus.image
        try:
            intensity = nucleus.image_intensity
        except AttributeError:
            intensity = nucleus.intensity_image
        stain = intensity[mask]
        horizontal = np.abs(np.diff(intensity, axis=1))[mask[:, 1:] & mask[:, :-1]]
        vertical = np.abs(np.diff(intensity, axis=0))[mask[1:, :] & mask[:-1, :]]
        neighbors = horizontal.size + vertical.size
        texture = float((horizontal.sum() + vertical.sum()) / neighbors) if neighbors else None
        result.append(dict(x=x, y=y, area=nucleus.area, eccentricity=nucleus.eccentricity,
                           solidity=nucleus.solidity, hematoxylin_mean=float(stain.mean()),
                           hematoxylin_std=float(stain.std()), hematoxylin_neighbor_delta=texture))
    return result


def write_tile(output, tile, cells):
    (output / f"{tile}.json").write_text(json.dumps(cells, allow_nan=False) + "\n")


def finish(args, tool, count, **settings):
    metadata = dict(tool=tool, split=args.split, tiles=count,
                    source="virtual" if args.virtual_dir else "real", settings=settings)
    (args.output / "COMPLETE.json").write_text(json.dumps(metadata, indent=2) + "\n")


def segment(args, tool, predict, **settings):
    import numpy as np
    import tifffile

    args.output.mkdir(parents=True)
    for count, (tile, path, size) in enumerate(images(args), 1):
        image = rgb(path, size)
        try:
            labels = np.asarray(predict(image), dtype=np.int32)
        except Exception as exc:
            raise RuntimeError(f"{tool} prediction failed on {tile}: {path}: {exc}") from exc
        write_tile(args.output, tile, features(labels, image))
        tifffile.imwrite(args.output / f"{tile}.tif", labels)
    finish(args, tool, count, **settings)
