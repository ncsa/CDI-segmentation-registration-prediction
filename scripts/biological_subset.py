"""Choose the fixed training tiles used for every proposal."""
import csv
import hashlib
import os
from pathlib import Path


def select_training(root, per_specimen, seed, output):
    with (root / "train.tsv").open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = list(reader)
        fields = reader.fieldnames
    groups = {}
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Training manifest contains a different split")
        groups.setdefault(row["sample_id"], []).append(row)
    with output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t")
        writer.writeheader()
        for group in groups.values():
            ordered = sorted(group, key=lambda row: hashlib.sha256(
                f"{seed}:{row['tile_id']}".encode()).digest())
            writer.writerows(ordered[:per_specimen])


def evaluation_manifest(root, split):
    override = os.environ.get("BIO_TRAIN_MANIFEST")
    return Path(override) if override and split == "train" else root / f"{split}.tsv"
