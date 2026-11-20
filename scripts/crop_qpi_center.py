#!/usr/bin/env python3
"""Save a center QPI crop as a display-only contrast-stretched JPEG."""
import argparse
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qpi-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--crop-size', type=int, default=8192)
    args = parser.parse_args()
    if args.crop_size <= 0:
        parser.error('--crop-size must be positive')
    if not args.output_dir.is_dir():
        parser.error('Create the output directory first')
    preview = args.output_dir/'qpi_center.jpg'
    if preview.exists():
        parser.error('Output files already exist; use a different directory')

    with tifffile.TiffFile(args.qpi_file) as tif:
        series = tif.series[0]
        axes, shape = series.axes, series.shape
        if axes.count('Y') != 1 or axes.count('X') != 1:
            parser.error(f'Cannot identify spatial axes: {axes}')
        if any(n != 1 for a, n in zip(axes, shape) if a not in 'YX'):
            parser.error(f'Expected single-plane, single-channel QPI: {axes} {shape}')
        h, w = shape[axes.index('Y')], shape[axes.index('X')]
        size = args.crop_size
        if min(h, w) < size:
            parser.error(f'Image {w}x{h} cannot supply a {size}x{size} crop')
        x, y = (w-size)//2, (h-size)//2
        slices = tuple(slice(y, y+size) if a == 'Y' else
                       slice(x, x+size) if a == 'X' else 0 for a in axes)
        store = series.aszarr()
        try:
            crop = np.asarray(zarr.open(store, mode='r')[slices])
            if axes.index('X') < axes.index('Y'):
                crop = crop.T
        finally:
            store.close()

    valid = np.isfinite(crop) & (crop != 0)
    low, high = np.percentile(crop[valid], [1, 99]) if valid.any() else (0, 1)
    if high <= low:
        high = low+1
    values = np.nan_to_num(crop.astype(np.float32), nan=float(low),
                           posinf=float(high), neginf=float(low))
    display = (np.clip((values-low)/(high-low), 0, 1)*255).astype(np.uint8)
    display[~valid] = 0
    Image.fromarray(display).save(preview, quality=95, subsampling=0)
    print(f'Original crop origin (x,y): ({x}, {y}); size: {size}x{size}')
    print(f'Display JPEG (1st–99th percentile stretch): {preview}')


if __name__ == '__main__':
    main()
