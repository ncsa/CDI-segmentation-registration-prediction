# Retry the seven unsuccessful center pairs

Transfer these updated files to matching locations under PROJECT_DIR:

- scripts/register_center_major_structures.py
- scripts/register_all_major_structures.py
- scripts/run_major_structures_retry.sh
- manifest/major_structures_retry.tsv

The main manifest/pair_transformations.tsv also corrects AA21249-1 ROI2's H&E filename to AA21249-1_ROI1_HE.tif. Recorded opposite-ROI pairings remain unchanged for AA21249-1, AA21251-1 ROI2/3, and AA21254-1.

In your existing Slurm template, use this single body:

```bash
bash /projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2/scripts/run_major_structures_retry.sh
```

This runs all seven sequentially in one job and writes major_structures_retry_v2, preserving major_structures_all_v1. Use a new output root for another run, e.g. `OUTPUT_DIR=/path/to/new_output bash .../run_major_structures_retry.sh`. Use the same resource configuration as before, with extra wall time for more features/search scales.

Changes are explicit retry settings, not new defaults for successful pairs:

- `--fit-crop`: if 8096 exceeds either source dimension, use the largest square fitting both oriented images. Log original/oriented dimensions, axes, and shapes; save requested and actual size in result.json. No padding or source resizing. Without this flag, the worker still fails with a detailed dimensions message.
- Scale bounds 0.97–1.03. Uploaded results had supported candidates at 1.020943 (AA21249-1 ROI1, 25 inliers) and 1.021117 (AA21251-1 ROI1, 10 inliers), rejected by the old 1.02 cap.
- AA21249-1 ROI2 had five inliers at 1.020648. AA21254-1 ROI1 had three inliers near scale 1. Their support remains insufficient: minimum six inliers and 2% hull coverage are retained.
- Search sigmas 1, 1.5, 2, 3, 4, 8; up to 12000 SIFT features; mutual ratio threshold 0.85; RANSAC threshold remains five search pixels. More candidate matches may include false matches; inspect output comparisons.

Each pair gets a log and output folder; summary.tsv reports outcomes. The new header logging should reveal why the three sources do not fit 8096. The old error did not log actual dimensions, so those sizes cannot be determined from the uploaded logs. Verify the new shapes before assuming this was simply a small slide; the loader reads TIFF series zero and logs its axes/shape. Unexpected dimensions may indicate a series/layout issue requiring a separate loader correction.

This center-alignment retry retains existing TIFF outputs, unlike the separate PNG/JPG-only global spot-check tool. Real matching must be tested on the cluster. Local checks covered command generation, seven pair mappings, safeguard logic, Python syntax, and Bash syntax; no matching-quality claim is made.
