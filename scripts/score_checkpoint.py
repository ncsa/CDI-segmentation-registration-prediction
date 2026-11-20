"""Score one checkpoint and one nucleus tool, overall and by specimen and ROI."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

FEATURES = ("area", "eccentricity", "solidity", "hematoxylin_mean", "hematoxylin_std",
            "hematoxylin_neighbor_delta")


def match(real, virtual, tolerance):
    if not real or not virtual:
        return []
    distances = cdist([(c["x"], c["y"]) for c in real], [(c["x"], c["y"]) for c in virtual])
    valid = distances <= tolerance
    # One invalid edge costs more than all possible valid edges together.
    penalty = (min(distances.shape) + 1) * tolerance
    left, right = linear_sum_assignment(np.where(valid, distances, penalty))
    return [(real[i], virtual[j]) for i, j in zip(left, right) if valid[i, j]]


class Summary:
    def __init__(self):
        self.tiles = self.real = self.virtual = self.matched = 0
        self.classes = Counter()
        self.errors = Counter()
        self.feature_counts = Counter()
        self.shape_agreement = 0.0

    def add(self, real, virtual, matched, typed):
        self.tiles += 1
        self.real += len(real)
        self.virtual += len(virtual)
        self.matched += len(matched)
        for reference, prediction in matched:
            if typed:
                self.classes[reference["type"], prediction["type"]] += 1
            else:
                area = min(reference["area"], prediction["area"]) / max(reference["area"], prediction["area"])
                eccentricity = 1 - abs(reference["eccentricity"] - prediction["eccentricity"])
                solidity = 1 - abs(reference["solidity"] - prediction["solidity"])
                self.shape_agreement += (area + eccentricity + solidity) / 3
                for feature in FEATURES:
                    real_value, virtual_value = reference[feature], prediction[feature]
                    if real_value is not None and virtual_value is not None:
                        self.errors[feature] += abs(real_value - virtual_value)
                        self.feature_counts[feature] += 1

    def result(self, typed):
        result = dict(tiles=self.tiles, real=self.real, virtual=self.virtual, matched=self.matched,
                      precision=ratio(self.matched, self.virtual), recall=ratio(self.matched, self.real),
                      f1=ratio(2 * self.matched, self.real + self.virtual))
        if not typed:
            result["shape_f1"] = ratio(2 * self.shape_agreement, self.real + self.virtual)
            result["morphology_mae"] = {feature: ratio(self.errors[feature], self.feature_counts[feature])
                                        for feature in FEATURES}
            result["morphology_n"] = {feature: self.feature_counts[feature] for feature in FEATURES}
            return result
        labels = sorted({label for pair in self.classes for label in pair})
        matrix = np.array([[self.classes[a, b] for b in labels] for a in labels], dtype=int)
        expected = observed = None
        agreement = {}
        if self.matched:
            actual = matrix.sum(axis=1)
            predicted = matrix.sum(axis=0)
            observed = float(np.trace(matrix) / self.matched)
            expected = float(np.dot(actual.astype(float), predicted) / self.matched ** 2)
            agreement = {str(label): ratio(int(matrix[i, i]), int(actual[i]))
                         for i, label in enumerate(labels)}
        result["typed_f1"] = ratio(2 * sum(self.classes[k, k] for k in labels), self.real + self.virtual)
        result.update(labels=labels, confusion_matrix=matrix.tolist(), per_class_agreement=agreement,
                      kappa=(observed - expected) / (1 - expected) if expected is not None and expected < 1 else None)
        return result


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--virtual", type=Path, required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--tolerance-px", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance_px) or args.tolerance_px <= 0:
        parser.error("Tolerance must be finite and positive")

    real_meta = json.loads((args.real / "COMPLETE.json").read_text())
    virtual_meta = json.loads((args.virtual / "COMPLETE.json").read_text())
    if (real_meta["source"] != "real" or virtual_meta["source"] != "virtual"
            or dict(real_meta, source="virtual") != virtual_meta):
        raise ValueError("Real and virtual nuclei must use the same split and tool settings")
    typed = real_meta["tool"] in ("cellvit", "hovernet")
    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != real_meta["tiles"] or any(row["split"] != real_meta["split"] for row in rows):
        raise ValueError("Manifest does not match prediction split")

    groups = {("overall", "all"): Summary()}
    for row in rows:
        name = f"{row['tile_id']}.json"
        real = json.loads((args.real / name).read_text())
        virtual = json.loads((args.virtual / name).read_text())
        matched = match(real, virtual, args.tolerance_px)
        for key in (("overall", "all"), ("specimen", row["sample_id"]), ("roi", row["pair_id"])):
            groups.setdefault(key, Summary()).add(real, virtual, matched, typed)
    result = dict(checkpoint=args.checkpoint_id, tool=real_meta["tool"], split=real_meta["split"],
                  tolerance_px=args.tolerance_px,
                  scores=[dict(level=level, group=group, **summary.result(typed))
                          for (level, group), summary in groups.items()])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
