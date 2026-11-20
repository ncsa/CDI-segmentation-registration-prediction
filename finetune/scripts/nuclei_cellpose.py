"""Run Cellpose CPSAM on real or generated H&E tiles."""
import argparse

from nuclei_io import arguments, segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    from cellpose.models import CellposeModel

    model = CellposeModel(gpu=not args.cpu, pretrained_model="cpsam")
    segment(args, "cellpose", lambda image: model.eval(image)[0], model="cpsam")


if __name__ == "__main__":
    main()
