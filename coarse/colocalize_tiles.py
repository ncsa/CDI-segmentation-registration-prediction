#!/usr/bin/env python3
"""
colocalize_tiles.py

For each CD4/CD8 positive pixel in the lamina propria (gray area = phase Cy1
has NO segmented cell), check whether a DAPI nucleus is present at that location.

Run twice:
    Baseline  (4A): use original DAPI masks (seg_dapi/)
    Corrected (4B): use DAPI_corrected mask (dapi_corrected_masks.tiff)

Metric per tile:
    For CD4/CD8 pixels in phase-Cy1-unsegmented regions:
        WITH DAPI nucleus    → green  (signal supported by nucleus = good registration)
        WITHOUT DAPI nucleus → red    (signal not supported by nucleus = misregistration)

    score = n_with_dapi / (n_with_dapi + n_without_dapi)

Outputs per tile:
    tile_R_C_coloc.png    3-panel: Phase Cy1 | CD4 overlay | CD8 overlay
    tile_R_C_coloc.csv    per-pixel summary stats

Usage:
    python colocalize_tiles.py \\
        <phase_cy1_seg_dir> \\
        <dapi_mask>            full-slide DAPI mask TIFF (or per-tile dir) \\
        <phase_cy1.tiff> \\
        <cd4.tiff> \\
        <cd8.tiff> \\
        <tiles_tsv> \\
        <tile_idx> \\
        <out_dir> \\
        [--dapi_is_dir]        if dapi_mask is a tile dir rather than full-slide TIFF
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage.filters import threshold_otsu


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
    raise ValueError(f"tile_idx {tile_idx} not found in {tsv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_crop(path, r0, r1, c0, c1):
    img = tifffile.imread(path)
    if img.ndim == 3:
        img = img[0] if img.shape[0] <= 4 else img[..., 0]
    return img[r0:r1, c0:c1]


def load_phase_seg_tile(seg_dir, r0, r1, c0, c1):
    fname = f"tile_{r0}_{r1}_{c0}_{c1}_masks.tiff"
    path = os.path.join(seg_dir, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Phase seg mask not found: {path}")
    return tifffile.imread(path).astype(np.int32)


def load_dapi_tile(dapi_mask_arg, dapi_is_dir, r0, r1, c0, c1):
    if dapi_is_dir:
        fname = f"tile_{r0}_{r1}_{c0}_{c1}_masks.tiff"
        path = os.path.join(dapi_mask_arg, fname)
        return tifffile.imread(path).astype(np.int32)
    else:
        # full-slide TIFF — crop
        return load_crop(dapi_mask_arg, r0, r1, c0, c1).astype(np.int32)


# ─────────────────────────────────────────────────────────────────────────────
# Thresholding fluorescence
# ─────────────────────────────────────────────────────────────────────────────

def threshold_fluorescence(img):
    """
    Otsu threshold on nonzero pixels to separate signal from background.
    Returns binary mask of positive pixels.
    """
    flat = img.ravel()
    nonzero = flat[flat > 0]
    if len(nonzero) < 100:
        return np.zeros(img.shape, dtype=bool)
    try:
        t = threshold_otsu(nonzero)
    except Exception:
        t = nonzero.mean() + nonzero.std()
    return img > t


# ─────────────────────────────────────────────────────────────────────────────
# Core co-localization logic
# ─────────────────────────────────────────────────────────────────────────────

def compute_colocalization(phase_cy1_mask, dapi_mask, cd4, cd8):
    """
    For each CD4/CD8 positive pixel:
        - restrict to lamina propria: phase Cy1 has NO segmented cell
        - check if DAPI nucleus is present at that pixel

    Returns dict with counts and binary maps for visualization.
    """
    # lamina propria = gray area = phase Cy1 did NOT detect a cell
    lamina = phase_cy1_mask == 0

    # DAPI nucleus present
    dapi_present = dapi_mask > 0

    # fluorescence positive pixels
    cd4_pos = threshold_fluorescence(cd4)
    cd8_pos = threshold_fluorescence(cd8)

    # restrict to lamina propria
    cd4_lamina = cd4_pos & lamina
    cd8_lamina = cd8_pos & lamina

    # co-localization: fluorescence in lamina propria WITH DAPI nucleus
    cd4_with_dapi    = cd4_lamina & dapi_present
    cd4_without_dapi = cd4_lamina & ~dapi_present
    cd8_with_dapi    = cd8_lamina & dapi_present
    cd8_without_dapi = cd8_lamina & ~dapi_present

    def score(with_d, without_d):
        total = with_d.sum() + without_d.sum()
        return float(with_d.sum()) / max(int(total), 1)

    return {
        "cd4_with_dapi":    cd4_with_dapi,
        "cd4_without_dapi": cd4_without_dapi,
        "cd8_with_dapi":    cd8_with_dapi,
        "cd8_without_dapi": cd8_without_dapi,
        "lamina":           lamina,
        "dapi_present":     dapi_present,
        "n_cd4_with":    int(cd4_with_dapi.sum()),
        "n_cd4_without": int(cd4_without_dapi.sum()),
        "n_cd8_with":    int(cd8_with_dapi.sum()),
        "n_cd8_without": int(cd8_without_dapi.sum()),
        "score_cd4":     score(cd4_with_dapi, cd4_without_dapi),
        "score_cd8":     score(cd8_with_dapi, cd8_without_dapi),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────

def norm(img, p_lo=1, p_hi=99):
    lo = np.percentile(img, p_lo)
    hi = np.percentile(img, p_hi)
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-8), 0, 1)


def make_overlay(base_gray, with_dapi_mask, without_dapi_mask):
    """
    RGB overlay on grayscale background:
        green  = fluorescence WITH DAPI support (good registration)
        red    = fluorescence WITHOUT DAPI support (misregistration)
    """
    rgb = np.stack([base_gray] * 3, axis=-1)
    rgb[with_dapi_mask]    = [0.0, 1.0, 0.0]   # green
    rgb[without_dapi_mask] = [1.0, 0.0, 0.0]   # red
    return rgb


def save_figure(phase_cy1, cd4, cd8, result, r0, r1, c0, c1, out_path, label):
    phase_disp = norm(phase_cy1)
    cd4_disp   = norm(cd4)
    cd8_disp   = norm(cd8)

    phase_rgb = make_overlay(phase_disp,
                             result["cd4_with_dapi"] | result["cd8_with_dapi"],
                             result["cd4_without_dapi"] | result["cd8_without_dapi"])
    cd4_rgb   = make_overlay(cd4_disp,
                             result["cd4_with_dapi"],
                             result["cd4_without_dapi"])
    cd8_rgb   = make_overlay(cd8_disp,
                             result["cd8_with_dapi"],
                             result["cd8_without_dapi"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(phase_rgb, interpolation="nearest")
    axes[0].set_title(
        f"Phase Cy1 [{r0}:{r1}, {c0}:{c1}]\n{label}", fontsize=8)

    axes[1].imshow(cd4_rgb, interpolation="nearest")
    axes[1].set_title(
        f"CD4  with DAPI={result['n_cd4_with']}  "
        f"without={result['n_cd4_without']}  "
        f"score={result['score_cd4']:.3f}", fontsize=8)

    axes[2].imshow(cd8_rgb, interpolation="nearest")
    axes[2].set_title(
        f"CD8  with DAPI={result['n_cd8_with']}  "
        f"without={result['n_cd8_without']}  "
        f"score={result['score_cd8']:.3f}", fontsize=8)

    legend = [
        mpatches.Patch(color="green", label="Fluorescence WITH DAPI nucleus (good)"),
        mpatches.Patch(color="red",   label="Fluorescence WITHOUT DAPI nucleus (misregistered)"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=2, fontsize=9)

    for ax in axes:
        ax.axis("off")
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Segmentation-based CD4/CD8 co-localization with DAPI."
    )
    parser.add_argument("phase_cy1_seg_dir",
                        help="Directory with phase Cy1 tile masks from segment_nuclei.py")
    parser.add_argument("dapi_mask",
                        help="DAPI mask: full-slide TIFF (corrected) or tile dir (baseline)")
    parser.add_argument("phase_cy1",  help="Phase Cy1 TIFF (full slide)")
    parser.add_argument("cd4",        help="CD4 fluorescence TIFF (full slide)")
    parser.add_argument("cd8",        help="CD8 fluorescence TIFF (full slide)")
    parser.add_argument("tiles_tsv",  help="Tile parameter TSV from prepare_tiles.py")
    parser.add_argument("tile_idx",   type=int, help="Tile index (= SLURM_ARRAY_TASK_ID)")
    parser.add_argument("out_dir",    help="Output directory")
    parser.add_argument("--dapi_is_dir", action="store_true",
                        help="Set if dapi_mask is a tile directory (baseline mode). "
                             "Omit if dapi_mask is a full-slide corrected TIFF.")
    parser.add_argument("--label", default="",
                        help="Label for figure title (e.g. 'baseline' or 'corrected')")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ── Tile coordinates ──────────────────────────────────────────────────────
    r0, r1, c0, c1 = load_tile_coords(args.tiles_tsv, args.tile_idx)
    tag = f"tile_{r0}_{r1}_{c0}_{c1}"
    print(f"Tile {args.tile_idx}: [{r0}:{r1}, {c0}:{c1}]  label={args.label}")

    # ── Load masks and images ─────────────────────────────────────────────────
    print("Loading phase Cy1 seg mask...")
    phase_cy1_mask = load_phase_seg_tile(args.phase_cy1_seg_dir, r0, r1, c0, c1)

    print("Loading DAPI mask...")
    dapi_mask = load_dapi_tile(args.dapi_mask, args.dapi_is_dir, r0, r1, c0, c1)

    print("Loading fluorescence crops...")
    phase_cy1 = load_crop(args.phase_cy1, r0, r1, c0, c1)
    cd4       = load_crop(args.cd4,       r0, r1, c0, c1)
    cd8       = load_crop(args.cd8,       r0, r1, c0, c1)

    # ── Co-localization ───────────────────────────────────────────────────────
    result = compute_colocalization(phase_cy1_mask, dapi_mask, cd4, cd8)

    print(f"  CD4: {result['n_cd4_with']} with DAPI / "
          f"{result['n_cd4_without']} without  score={result['score_cd4']:.3f}")
    print(f"  CD8: {result['n_cd8_with']} with DAPI / "
          f"{result['n_cd8_without']} without  score={result['score_cd8']:.3f}")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_path = os.path.join(args.out_dir, f"{tag}_coloc.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tile_idx", "r0", "r1", "c0", "c1", "label",
                         "n_cd4_with_dapi", "n_cd4_without_dapi", "score_cd4",
                         "n_cd8_with_dapi", "n_cd8_without_dapi", "score_cd8"])
        writer.writerow([args.tile_idx, r0, r1, c0, c1, args.label,
                         result["n_cd4_with"],    result["n_cd4_without"],
                         f"{result['score_cd4']:.4f}",
                         result["n_cd8_with"],    result["n_cd8_without"],
                         f"{result['score_cd8']:.4f}"])
    print(f"  CSV: {csv_path}")

    # ── Save figure ───────────────────────────────────────────────────────────
    fig_path = os.path.join(args.out_dir, f"{tag}_coloc.png")
    save_figure(phase_cy1, cd4, cd8, result, r0, r1, c0, c1, fig_path, args.label)
    print(f"  Figure: {fig_path}")

    print("Done.")


if __name__ == "__main__":
    main()
