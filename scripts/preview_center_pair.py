#!/usr/bin/env python3
"""Read untouched center crops; save QPI left and H&E right as a JPEG."""
import argparse
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image


def center_crop(path, size):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes = series.axes
        dimensions = dict(zip(axes, series.shape))
        h, w = dimensions['Y'], dimensions['X']
        x, y = max(0, (w-size)//2), max(0, (h-size)//2)
        slices = {'Y': slice(y, min(h, y+size)),
                  'X': slice(x, min(w, x+size)),
                  'C': slice(None), 'S': slice(None)}
        store = series.aszarr()
        try:
            raw = np.asarray(zarr.open(store, mode='r')[tuple(slices[a] for a in axes)])
        finally:
            store.close()
        order = sorted(range(len(axes)), key=lambda i: {'Y': 0, 'X': 1, 'C': 2, 'S': 3}[axes[i]])
        raw = raw.transpose(order)
        raw = raw.reshape(raw.shape[0], raw.shape[1], -1)
        print(f'{path}: crop origin x={x}, y={y}; saved field {raw.shape[1]}x{raw.shape[0]}')
        return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qpi-file', type=Path, required=True)
    parser.add_argument('--he-file', type=Path, required=True)
    parser.add_argument('--output-file', type=Path, required=True)
    parser.add_argument('--crop-size', type=int, required=True)
    args = parser.parse_args()

    qpi = center_crop(args.qpi_file, args.crop_size)[:, :, 0]
    valid = np.isfinite(qpi) & (qpi != 0)
    low, high = np.percentile(qpi[valid], [1, 99])
    values = np.nan_to_num(qpi.astype('float32'), nan=float(low), posinf=float(high), neginf=float(low))
    display = (np.clip((values-low)/max(float(high-low), 1e-6), 0, 1)*255).astype('uint8')
    display[~valid] = 0
    qimage = Image.fromarray(display).convert('RGB')
    del qpi, valid, values, display
    he = center_crop(args.he_file, args.crop_size)
    himage = Image.fromarray(he)
    sheet = Image.new('RGB', (qimage.width+himage.width, max(qimage.height, himage.height)))
    sheet.paste(qimage, (0, 0))
    sheet.paste(himage, (qimage.width, 0))
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output_file, format='JPEG', quality=95, subsampling=0)
    print(f'Saved {args.output_file}; QPI left, H&E right; no geometric changes')


main()
