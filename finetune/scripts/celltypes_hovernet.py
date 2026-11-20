"""Classify nuclei on the tile grid with TIAToolbox 1.6 HoVer-Net CoNSeP."""
import argparse
from pathlib import Path

from nuclei_io import arguments, finish, images, records, write_tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import joblib
    from tiatoolbox.models.engine.nucleus_instance_segmentor import NucleusInstanceSegmentor

    model_name = "hovernet_original-consep"
    segmentor = NucleusInstanceSegmentor(pretrained_model=model_name, batch_size=4)
    batch = {str(path): tile for tile, path, _ in images(args)}
    args.output.mkdir(parents=True)
    predictions = segmentor.predict(list(batch), mode="tile", device=args.device,
                                    save_dir=str(args.output / "raw"), crash_on_exception=True)
    if {str(Path(path).resolve()) for path, _ in predictions} != batch.keys():
        raise ValueError("HoVer-Net did not return every tile")
    for path, stem in predictions:
        cells = joblib.load(f"{stem}.dat")
        write_tile(args.output, batch[str(Path(path).resolve())], records(cells))
    finish(args, "hovernet", len(batch), model=model_name)


if __name__ == "__main__":
    main()
