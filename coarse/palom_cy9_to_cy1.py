#!/usr/bin/env python3
"""
palom_cy9_to_cy1.py

Compute a global affine transform from Phase Cy9 to Phase Cy1 using palom,
then apply it to warp the DAPI segmentation mask into Cy1 space.

Outputs:
    dapi_corrected_masks.tiff   — DAPI mask warped to Cy1 space (nearest-neighbor)
    transform_cy9_to_cy1.csv    — 3x3 affine matrix

Usage:
    python palom_cy9_to_cy1.py \\
        <phase_cy1.tiff> \\
        <phase_cy9.tiff> \\
        <dapi_masks_dir> \\
        <out_dir>

Note:
    dapi_masks_dir contains per-tile mask TIFFs from segment_nuclei.py.
    This script reconstructs the full-slide DAPI mask from tiles,
    applies the affine warp, then saves the corrected full-slide mask.
"""

import argparse
import csv
import os
import numpy as np
import tifffile
import dask.array as da
import palom
import palom.align
from scipy.ndimage import affine_transform


# ─────────────────────────────────────────────────────────────────────────────
# Reconstruct full-slide mask from tiles
# ─────────────────────────────────────────────────────────────────────────────

def reconstruct_mask(masks_dir, H, W):
    """
    Reconstruct full-slide mask from per-tile mask TIFFs.
    Tile coordinates are parsed from filenames: tile_r0_r1_c0_c1_masks.tiff
    Labels are kept unique across tiles by offsetting per tile.
    """
    print("Reconstructing full-slide DAPI mask from tiles...")
    full_mask = np.zeros((H, W), dtype=np.int32)
    label_offset = 0

    tiles = sorted([
        f for f in os.listdir(masks_dir)
        if f.endswith("_masks.tiff") and f.startswith("tile_")
    ])

    for fname in tiles:
        # parse tile_r0_r1_c0_c1_masks.tiff
        parts = fname.replace("_masks.tiff", "").split("_")
        # parts: ['tile', r0, r1, c0, c1]
        r0, r1, c0, c1 = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])

        tile_mask = tifffile.imread(os.path.join(masks_dir, fname)).astype(np.int32)

        # offset labels so they are unique across tiles
        nonzero = tile_mask > 0
        tile_mask[nonzero] += label_offset
        label_offset = tile_mask.max()

        full_mask[r0:r1, c0:c1] = tile_mask
        print(f"  {fname}: [{r0}:{r1}, {c0}:{c1}]  max_label={label_offset}")

    print(f"  Total cells in full mask: {label_offset}")
    return full_mask


# ─────────────────────────────────────────────────────────────────────────────
# Palom registration
# ─────────────────────────────────────────────────────────────────────────────

def register_cy9_to_cy1(phase_cy1_path, phase_cy9_path, downsample=16):
    """
    Use palom to compute affine transform from Phase Cy9 to Phase Cy1.
    Mirrors the pattern in verify_fluo_registration_palom.py.
    Returns the 3x3 affine matrix (numpy array).
    """
    import dask.array as da

    print("Running palom registration: Phase Cy9 → Phase Cy1...")
    print(f"  Loading images (downsample={downsample} for thumbnails)...")

    cy1_img = tifffile.imread(phase_cy1_path)
    cy9_img = tifffile.imread(phase_cy9_path)

    if cy1_img.ndim == 3:
        cy1_img = cy1_img[0] if cy1_img.shape[0] <= 4 else cy1_img[..., 0]
    if cy9_img.ndim == 3:
        cy9_img = cy9_img[0] if cy9_img.shape[0] <= 4 else cy9_img[..., 0]

    cy1_da = da.from_array(cy1_img, chunks=(2048, 2048))
    cy9_da = da.from_array(cy9_img, chunks=(2048, 2048))

    cy1_thumb = cy1_img[::downsample, ::downsample]
    cy9_thumb = cy9_img[::downsample, ::downsample]

    print(f"  cy1 shape={cy1_img.shape}  thumb={cy1_thumb.shape}")
    print(f"  cy9 shape={cy9_img.shape}  thumb={cy9_thumb.shape}")

    aligner = palom.align.Aligner(
        ref_img=cy1_da,
        moving_img=cy9_da,
        ref_thumbnail=cy1_thumb,
        moving_thumbnail=cy9_thumb,
        ref_thumbnail_down_factor=downsample,
        moving_thumbnail_down_factor=downsample,
    )
    aligner.coarse_register_affine(n_keypoints=4000)

    # affine_matrix is the full-resolution 3x3 homogeneous matrix mapping
    # moving (Cy9) -> ref (Cy1). (coarse_affine_matrix is thumbnail-space,
    # with translations ~downsample-x smaller; we warp full-res so use this.)
    mx = np.array(aligner.affine_matrix)
    print(f"  Full-resolution affine matrix (Cy9 -> Cy1):\n{mx}")
    return mx


# ─────────────────────────────────────────────────────────────────────────────
# Apply affine to mask (nearest-neighbor to preserve integer labels)
# ─────────────────────────────────────────────────────────────────────────────

def warp_mask(mask, affine_matrix, output_shape):
    """
    Apply a 3x3 affine matrix (homogeneous coords) to a labeled mask
    using nearest-neighbor interpolation to preserve integer label values.

    affine_matrix: 3x3 numpy array in homogeneous coordinates
                   maps Cy1 pixel → Cy9 pixel (inverse transform for scipy)
    """
    print("Warping DAPI mask to Cy1 space...")

    # scipy.ndimage.affine_transform applies the INVERSE transform:
    # for each output pixel, it computes where to sample in the input.
    # So we need the matrix that maps Cy1 coords → Cy9 coords.
    # palom's coarse_affine_matrix maps moving (Cy9) → ref (Cy1),
    # so we invert it for the reverse lookup.
    mx_inv = np.linalg.inv(affine_matrix)

    # Extract 2x2 linear part and offset from 3x3 homogeneous matrix
    linear = mx_inv[:2, :2]
    offset = mx_inv[:2, 2]

    warped = affine_transform(
        mask.astype(np.float32),
        matrix=linear,
        offset=offset,
        output_shape=output_shape,
        order=0,           # nearest-neighbor — preserves integer labels
        mode="constant",
        cval=0,
    ).astype(np.int32)

    print(f"  Warped mask: {warped.shape}  max_label={warped.max()}")
    return warped


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Palom Cy9→Cy1 registration and DAPI mask correction."
    )
    parser.add_argument("phase_cy1",    help="Phase Cy1 TIFF (reference)")
    parser.add_argument("phase_cy9",    help="Phase Cy9 TIFF (moving)")
    parser.add_argument("dapi_seg_dir", help="Directory with per-tile DAPI mask TIFFs")
    parser.add_argument("out_dir",      help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ── Get image shape from reference ────────────────────────────────────────
    with tifffile.TiffFile(args.phase_cy1) as tif:
        page = tif.pages[0]
        H, W = page.shape[0], page.shape[1]
    print(f"Reference shape: {H} x {W} px")

    # ── Reconstruct full DAPI mask ────────────────────────────────────────────
    full_mask = reconstruct_mask(args.dapi_seg_dir, H, W)

    # ── Palom registration ────────────────────────────────────────────────────
    affine_mx = register_cy9_to_cy1(args.phase_cy1, args.phase_cy9)

    # ── Save transform matrix ─────────────────────────────────────────────────
    mx_path = os.path.join(args.out_dir, "transform_cy9_to_cy1.csv")
    with open(mx_path, "w", newline="") as f:
        writer = csv.writer(f)
        for row in affine_mx:
            writer.writerow([f"{v:.8f}" for v in row])
    print(f"  Transform saved: {mx_path}")

    # ── Warp DAPI mask ────────────────────────────────────────────────────────
    corrected_mask = warp_mask(full_mask, affine_mx, (H, W))

    corrected_path = os.path.join(args.out_dir, "dapi_corrected_masks.tiff")
    tifffile.imwrite(corrected_path, corrected_mask)
    print(f"  Corrected mask saved: {corrected_path}")

    print("Done.")


if __name__ == "__main__":
    main()
