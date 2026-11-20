"""Render one SPAGHETTI checkpoint or the original baseline as RGB TIFFs."""

from finetune_data import inference_tiles, inference_arguments, write_predictions


def main():
    args = inference_arguments(__doc__).parse_args()
    from spaghetti.inferences import Spaghetti

    _, tiles = inference_tiles(args, "spaghetti")
    model = Spaghetti(str(args.checkpoint))
    write_predictions(args, tiles, lambda source: model.inference(
        [source * 2 - 1], names=["tile"], save_path=None)[0])


if __name__ == "__main__":
    main()
