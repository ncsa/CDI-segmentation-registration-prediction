#!/usr/bin/env python3
"""
segment_dapi_stardist.py

Segment DAPI nuclei for one tile using StarDist 2D_versatile_fluo model.
Drop-in replacement for segment_nuclei.py (DAPI mode) with better detection
of dense, touching, and dim nuclei.

Outputs (same format as segment_nuclei.py for pipeline compatibility):
    tile_R_C_masks.tiff       labeled mask (int32)
    tile_R_C_centroids.csv    label, row_px, col_px, area_px2
    tile_R_C_qc.png           segmentation overlay

Usage:
    python segment_dapi_stardist.py \\
        <dapi.tiff> <tiles.tsv> <tile_idx> <out_dir> \\
        [--prob_thresh 0.5] [--nms_thresh 0.4]

SLURM array usage:
    See run_segment_dapi.sh

Parameters:
    prob_thresh : object probability threshold (default 0.5, lower = more detections)
    nms_thresh  : non-maximum suppression overlap threshold (default 0.4)
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries

# ─────────────────────────────────────────────────────────────────────────────
# Model — loaded once at process start, not per-call
# ─────────────────────────────────────────────────────────────────────────────
from stardist.models import StarDist2D
from csbdeep.utils import normalize

# put the model dir here
MODEL_BASEDIR = 
MODEL_NAME    = "stardist_model"
_MODEL = StarDist2D(config=None, name=MODEL_NAME, basedir=MODEL_BASEDIR)


# ─────────────────────────────────────────────────────────────────────────────
# Tile coordinate loading
# ─────────────────────────────────────────────────────────────────────────────

def load_tile_coords(tsv_path, tile_idx):
    with open(tsv_path) as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if int(parts[0]) == tile_idx:
                return int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Image loading
# ─────────────────────────────────────────────────────────────────────────────

def load_tile(path, r0, r1, c0, c1):
    img = tifffile.imread(path)
    if img.ndim == 3:
        img = img[0] if img.shape[0] <= 4 else img[..., 0]
    return img[r0:r1, c0:c1]


# ─────────────────────────────────────────────────────────────────────────────
# StarDist segmentation
# ─────────────────────────────────────────────────────────────────────────────

def make_tissue_mask(phase_tile, threshold=25):
    """
    Derive tissue mask from Cy9 phase tile.
    Phase background is flat gray (~9983); tissue deviates from the median.
    Returns binary mask: True = tissue, False = background.
    threshold=25 is more inclusive than previous 50, capturing lamina propria.
    """
    background = np.median(phase_tile)
    return np.abs(phase_tile.astype(np.float32) - background) > threshold


def run_stardist(dapi_tile, phase_tile, prob_thresh, nms_thresh, phase_mask_thresh=25, hi=None):
    """
    Run StarDist 2D_versatile_fluo on a single DAPI tile.

    Normalization: percentiles computed from DAPI nonzero pixels only,
    avoiding the 99% background zeros from dominating the percentile
    computation and collapsing all signal to zero.

    Post-filter: detections outside the phase Cy9 tissue mask are zeroed out,
    removing false positives in background regions.

    Parameters
    ----------
    dapi_tile   : 2D uint array, corrected DAPI tile
    phase_tile  : 2D uint array, Cy9 phase tile (same spatial region)
    prob_thresh : minimum object probability
    nms_thresh  : NMS overlap threshold

    Returns
    -------
    masks : 2D int32 labeled array
    """
    model = _MODEL

    # Use DAPI nonzero pixels for normalization — avoids zeros (99% of tile)
    # dominating percentiles and making signal invisible to StarDist
    dapi_signal = dapi_tile[dapi_tile > 0]
    print(f"  DAPI nonzero pixels: {len(dapi_signal)} "
          f"({100*len(dapi_signal)/dapi_tile.size:.2f}% of tile)")

    if len(dapi_signal) < 100:
        print("  Fewer than 100 nonzero DAPI pixels — returning empty mask.")
        return np.zeros(dapi_tile.shape, dtype=np.int32)

    p_lo = np.percentile(dapi_signal, 1)
    p_hi = np.percentile(dapi_signal, 99.8)
    # Use hi from ImageJ Auto B&C as normalization ceiling if available.
    # This prevents bright outliers from compressing dim nuclei into invisibility.
    if hi is not None:
        p_hi = min(p_hi, float(hi))
    print(f"  DAPI normalization: p_lo={p_lo:.1f}  p_hi={p_hi:.1f}  "
          f"(ImageJ hi cap={'yes' if hi is not None else 'no'})")

    img_norm = np.clip(
        (dapi_tile.astype(np.float32) - p_lo) / max(p_hi - p_lo, 1e-8),
        0, 1
    )
    # Background zeros remain zero after normalization (0 - p_lo clipped to 0)

    # predict_instances_big handles large tiles safely
    masks, _ = model.predict_instances_big(
        img_norm,
        axes="YX",
        block_size=1024,
        min_overlap=128,
        prob_thresh=prob_thresh,
        nms_thresh=nms_thresh,
    )
    masks = masks.astype(np.int32)
    print(f"  StarDist raw detections: {masks.max()}")

    # Post-filter: zero out detections outside phase Cy9 tissue mask
    tissue_mask = make_tissue_mask(phase_tile, threshold=phase_mask_thresh)
    tissue_frac = tissue_mask.mean()
    print(f"  Phase tissue fraction: {tissue_frac:.3f}")
    masks[~tissue_mask] = 0

    # Relabel after masking to ensure contiguous label integers
    from skimage.measure import label as relabel
    masks = relabel(masks > 0, connectivity=2).astype(np.int32)

    return masks


# ─────────────────────────────────────────────────────────────────────────────
# Centroid extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_centroids(masks, r0, c0):
    props = regionprops(masks)
    return [
        (int(p.label),
         float(p.centroid[0]) + r0,
         float(p.centroid[1]) + c0,
         int(p.area))
        for p in props
    ]


# ─────────────────────────────────────────────────────────────────────────────
# QC figure
# ─────────────────────────────────────────────────────────────────────────────

def save_qc(img, masks, out_path, r0, r1, c0, c1):
    p1  = np.percentile(img, 1)
    p99 = np.percentile(img, 99)
    img_norm = np.clip(
        (img.astype(np.float32) - p1) / max(p99 - p1, 1e-8), 0, 1)

    bounds = find_boundaries(masks, mode="outer")
    rgb = np.stack([img_norm] * 3, axis=-1)
    rgb[bounds] = [1.0, 0.0, 0.0]

    n_cells = int(masks.max())
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(img_norm, cmap="gray", interpolation="nearest")
    axes[0].set_title(
        f"DAPI input  [{r0}:{r1}, {c0}:{c1}]\n"
        f"p1={p1:.0f}  p99={p99:.0f}", fontsize=9)
    axes[1].imshow(rgb, interpolation="nearest")
    axes[1].set_title(
        f"StarDist  {n_cells} nuclei  (red = boundaries)", fontsize=9)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="StarDist DAPI segmentation — one tile (SLURM array worker)."
    )
    parser.add_argument("dapi",       help="DAPI TIFF (full slide, corrected)")
    parser.add_argument("phase_cy9",  help="Phase Cy9 TIFF (full slide, for tissue mask)")
    parser.add_argument("tiles_tsv",  help="Tile parameter TSV from prepare_tiles.py")
    parser.add_argument("tile_idx",   type=int, help="Tile index (= SLURM_ARRAY_TASK_ID)")
    parser.add_argument("out_dir",    help="Output directory")
    parser.add_argument("--prob_thresh", type=float, default=0.3,
                        help="StarDist probability threshold (default: 0.3)")
    parser.add_argument("--nms_thresh",  type=float, default=0.4,
                        help="StarDist NMS overlap threshold (default: 0.4)")
    parser.add_argument("--phase_mask_thresh", type=float, default=25,
                        help="Phase tissue mask deviation threshold (default: 25)")
    parser.add_argument("--thresholds_csv", default=None,
                        help="Path to thresholds.csv from preprocess_fluorescence.py. "
                             "Used to read per-image hi value for DAPI normalization.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ── Tile coordinates ──────────────────────────────────────────────────────
    coords = load_tile_coords(args.tiles_tsv, args.tile_idx)
    if coords is None:
        print(f"Tile {args.tile_idx} not in TSV — exiting cleanly.")
        return
    r0, r1, c0, c1 = coords
    tag = f"tile_{r0}_{r1}_{c0}_{c1}"
    print(f"Tile {args.tile_idx}: [{r0}:{r1}, {c0}:{c1}]  ({r1-r0}x{c1-c0} px)")

    # ── Load tiles ────────────────────────────────────────────────────────────
    print(f"Loading DAPI tile from: {args.dapi}")
    img = load_tile(args.dapi, r0, r1, c0, c1)
    print(f"  DAPI: dtype={img.dtype}  min={img.min()}  max={img.max()}  "
          f"p1={np.percentile(img,1):.0f}  p99={np.percentile(img,99):.0f}")

    print(f"Loading phase Cy9 tile from: {args.phase_cy9}")
    phase = load_tile(args.phase_cy9, r0, r1, c0, c1)
    print(f"  Phase: dtype={phase.dtype}  min={phase.min()}  max={phase.max()}")

    # ── Segment ───────────────────────────────────────────────────────────────
    print(f"Running StarDist  prob_thresh={args.prob_thresh}  "
          f"nms_thresh={args.nms_thresh}")
    # Look up hi from thresholds.csv if provided
    dapi_hi = None
    if args.thresholds_csv is not None:
        import csv as _csv
        dapi_fname = os.path.basename(args.dapi)
        with open(args.thresholds_csv) as _f:
            for row in _csv.DictReader(_f):
                if row["filename"] == dapi_fname:
                    dapi_hi = float(row["hi"])
                    print(f"  Read hi={dapi_hi} from thresholds CSV for {dapi_fname}")
                    break
        if dapi_hi is None:
            print(f"  WARNING: {dapi_fname} not found in {args.thresholds_csv}, "
                  f"hi cap not applied.")

    masks = run_stardist(img, phase, args.prob_thresh, args.nms_thresh,
                         args.phase_mask_thresh, hi=dapi_hi)
    n_cells = int(masks.max())
    print(f"  Detected: {n_cells} nuclei")

    if n_cells == 0:
        print("  WARNING: no nuclei detected. Try lowering --prob_thresh.")

    # ── Save mask ─────────────────────────────────────────────────────────────
    mask_path = os.path.join(args.out_dir, f"{tag}_masks.tiff")
    tifffile.imwrite(mask_path, masks)
    print(f"  Mask: {mask_path}")

    # ── Save centroids ────────────────────────────────────────────────────────
    centroids = extract_centroids(masks, r0, c0)
    csv_path = os.path.join(args.out_dir, f"{tag}_centroids.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "row_px", "col_px", "area_px2"])
        for lbl, row, col, area in centroids:
            writer.writerow([lbl, f"{row:.2f}", f"{col:.2f}", area])
    print(f"  Centroids: {csv_path}  ({len(centroids)} nuclei)")

    # ── QC figure ─────────────────────────────────────────────────────────────
    qc_path = os.path.join(args.out_dir, f"{tag}_qc.png")
    save_qc(img, masks, qc_path, r0, r1, c0, c1)
    print(f"  QC: {qc_path}")

    print("Done.")


if __name__ == "__main__":
    main()
