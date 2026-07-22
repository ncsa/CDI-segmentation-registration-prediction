#!/usr/bin/env python3
"""
prepare_tiles.py

Read image dimensions without loading the full image, compute non-overlapping
tile coordinates, and write a parameter file for SLURM job array parallelization.

Each line of the output TSV corresponds to one SLURM array task:
    tile_idx  r0  r1  c0  c1

Usage:
    python prepare_tiles.py <image.tiff> [--tile_size 2048] [--out tiles.tsv]

Example:
    python prepare_tiles.py \\
        ./fluorescence_images/GR1000241_R1b/GR1000241_R1b_Cy9_DAPI_Ex405_Em438_Stitchf_Reg.tiff \\
        --tile_size 2048 --out ./tiles_GR1000241_R1b.tsv

    Then submit with:
        sbatch --array=0-<N_TILES-1> run_segment.sh ./tiles_GR1000241_R1b.tsv
"""

import argparse
import os
import tifffile


def get_image_shape(path):
    """Read image H, W from TIFF metadata without loading pixel data."""
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        shape = page.shape  # (H, W) or (H, W, C)
        H = shape[0]
        W = shape[1]
    return H, W


def compute_tiles(H, W, tile_size):
    """
    Compute non-overlapping tile coordinates covering the full image.
    Edge tiles are clipped to image boundary (may be smaller than tile_size).

    Returns list of (r0, r1, c0, c1).
    """
    import math
    n_rows = math.ceil(H / tile_size)
    n_cols = math.ceil(W / tile_size)

    tiles = []
    for tr in range(n_rows):
        for tc in range(n_cols):
            r0 = tr * tile_size
            r1 = min(r0 + tile_size, H)
            c0 = tc * tile_size
            c1 = min(c0 + tile_size, W)
            tiles.append((r0, r1, c0, c1))

    return tiles, n_rows, n_cols


def main():
    parser = argparse.ArgumentParser(
        description="Compute tile coordinates for SLURM job array parallelization."
    )
    parser.add_argument("image", help="Path to reference TIFF (used only for shape)")
    parser.add_argument("--tile_size", type=int, default=2048,
                        help="Tile size in pixels (default: 2048)")
    parser.add_argument("--out", default="tiles.tsv",
                        help="Output TSV path (default: tiles.tsv)")
    args = parser.parse_args()

    print(f"Reading shape from: {args.image}")
    H, W = get_image_shape(args.image)
    print(f"  Image size: {H} x {W} px")

    tiles, n_rows, n_cols = compute_tiles(H, W, args.tile_size)
    n_tiles = len(tiles)
    print(f"  Tile size : {args.tile_size} px")
    print(f"  Grid      : {n_rows} rows x {n_cols} cols = {n_tiles} tiles")

    with open(args.out, "w") as f:
        f.write("tile_idx\tr0\tr1\tc0\tc1\n")
        for idx, (r0, r1, c0, c1) in enumerate(tiles):
            f.write(f"{idx}\t{r0}\t{r1}\t{c0}\t{c1}\n")

    print(f"  Written   : {args.out}")
    print()
    print("Submit segmentation job array with:")
    print(f"  sbatch --array=0-{n_tiles-1} run_segment.sh {args.out}")
    print()
    print("After segmentation completes, submit co-localization:")
    print(f"  sbatch --array=0-{n_tiles-1} run_colocalize.sh {args.out}")


if __name__ == "__main__":
    main()
