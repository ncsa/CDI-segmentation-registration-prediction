"""Run the StarDist H&E model on real or generated H&E tiles."""
import argparse

from nuclei_io import arguments, segment


def predict_labels(model, image):
    import numpy as np
    from csbdeep.utils import normalize
    from stardist.geometry import polygons_to_label
    from stardist.nms import non_maximum_suppression_sparse

    # Bound percentile extrapolation when a channel has a narrow intensity span.
    normalized = normalize(image, 1, 99.8, axis=(0, 1), clip=True)
    prob, dist, points = model.predict_sparse(normalized, prob_thresh=model.thresholds.prob)
    shape = image.shape[:2]
    if not len(prob):
        return np.zeros(shape, dtype=np.int32)

    # Keep obviously unsafe coordinates away from the native polygon conversion.
    # This is a numeric guard, not a biological size threshold.
    coordinate_limit = 1_000_000
    if (not np.isfinite(prob).all() or not np.isfinite(dist).all()
            or not np.isfinite(points).all() or np.any(dist < 0)
            or np.max(np.abs(points)) + np.max(dist) > coordinate_limit):
        raise ValueError(f"StarDist predicted unsafe polygon coordinates; max ray length={np.max(dist)}")

    points, prob, dist, _ = non_maximum_suppression_sparse(
        dist, prob, points, nms_thresh=model.thresholds.nms)
    return polygons_to_label(dist, points, prob=prob, shape=shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    args = parser.parse_args()

    from stardist.models import StarDist2D

    model = StarDist2D.from_pretrained("2D_versatile_he")
    segment(args, "stardist", lambda image: predict_labels(model, image),
            model="2D_versatile_he", preprocessing="percentile_1_99.8_clipped")


if __name__ == "__main__":
    main()
