"""Combine cell-level detection, type, and shape agreement into one loss."""
import json
from statistics import mean


def objective(score_dir):
    scores = {}
    for tool in ("cellpose", "stardist", "hovernet", "cellvit"):
        report = json.loads((score_dir / tool / "score.json").read_text())
        scores[tool] = next(score for score in report["scores"] if score["level"] == "overall")
        if scores[tool]["real"] == 0:
            raise ValueError(f"{tool} found no reference nuclei. Check tool setup or enlarge the training subset.")

    detection = mean(scores[tool]["f1"] for tool in ("cellpose", "stardist"))
    cell_type = mean(scores[tool]["typed_f1"] for tool in ("hovernet", "cellvit"))
    shape = mean(scores[tool]["shape_f1"] for tool in ("cellpose", "stardist"))
    return dict(loss=1 - mean((detection, cell_type, shape)),
                detection=detection, cell_type=cell_type, shape=shape)
