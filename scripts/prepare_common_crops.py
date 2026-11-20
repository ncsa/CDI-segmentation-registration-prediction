#!/usr/bin/env python3
"""Apply recorded QPI orientations and write paired native-pixel center-crop TIFFs."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
import zarr


class Slide:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.tiff = tifffile.TiffFile(self.path)
        series = self.tiff.series[0]
        self.axes = series.axes
        self.dtype = series.dtype
        dims = dict(zip(series.axes, series.shape))
        self.height, self.width = dims['Y'], dims['X']
        self.channels = dims.get('C', 1) * dims.get('S', 1)
        self.store = series.aszarr()
        self.array = zarr.open(self.store, mode='r')
        return self

    def __exit__(self, *exc):
        self.store.close()
        self.tiff.close()

    def read(self, x, y, w, h):
        slices = {'X': slice(x, x+w), 'Y': slice(y, y+h),
                  'C': slice(None), 'S': slice(None)}
        pixels = np.asarray(self.array[tuple(slices.get(a, 0) for a in self.axes)])
        axes = [a for a in self.axes if a in slices]
        order = [axes.index('Y'), axes.index('X')] + [i for i, a in enumerate(axes) if a in 'CS']
        pixels = pixels.transpose(order).reshape(h, w, self.channels)
        return pixels[:, :, 0] if self.channels == 1 else pixels


def oriented_tile(slide, operation, x, y, w, h):
    """Map one output tile back to its exact original source rectangle."""
    if operation == 'transpose':
        return slide.read(y, x, h, w).swapaxes(0, 1)
    if operation == 'rotate_cw90':
        return np.rot90(slide.read(y, slide.height-x-w, h, w), -1)
    if operation == 'flip_lr':
        return slide.read(slide.width-x-w, y, w, h)[:, ::-1]
    if operation == 'identity':
        return slide.read(x, y, w, h)
    raise ValueError(f'Unknown orientation: {operation}')


def write_crop(path, slide, operation, width, height, origin):
    side = 512

    def tiles():
        for y in range(0, height, side):
            for x in range(0, width, side):
                w, h = min(side, width-x), min(side, height-y)
                pixels = oriented_tile(slide, operation, origin[0]+x, origin[1]+y, w, h)
                tile = np.zeros((side, side) + pixels.shape[2:], dtype=slide.dtype)
                tile[:h, :w] = pixels
                yield tile

    rgb = slide.channels == 3
    shape = (height, width, 3) if rgb else (height, width)
    tifffile.imwrite(path, tiles(), shape=shape, dtype=slide.dtype,
                     tile=(side, side), bigtiff=True, compression='deflate',
                     photometric='rgb' if rgb else 'minisblack',
                     metadata={'axes': 'YXS' if rgb else 'YX'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with args.plan.open(newline='') as handle:
        pairs = list(csv.DictReader(handle, delimiter='\t'))
    records = []
    for pair in pairs:
        pair_id, operation = pair['pair_id'], pair['transform']
        qpi_path = args.input_dir / pair['qpi_file']
        he_path = args.input_dir / pair['he_file']
        qpi_out = output / pair_id / 'QPI.tif'
        he_out = output / pair_id / 'HE.tif'
        qpi_out.parent.mkdir(parents=True, exist_ok=True)
        with Slide(qpi_path) as qpi, Slide(he_path) as he:
            qw, qh = qpi.width, qpi.height
            if operation in ('transpose', 'rotate_cw90'):
                qw, qh = qh, qw
            width, height = min(qw, he.width), min(qh, he.height)
            qpi_origin = ((qw-width)//2, (qh-height)//2)
            he_origin = ((he.width-width)//2, (he.height-height)//2)
            with TemporaryDirectory(dir=qpi_out.parent) as temp:
                temp = Path(temp)
                write_crop(temp/'QPI.tif', qpi, operation, width, height, qpi_origin)
                write_crop(temp/'HE.tif', he, 'identity', width, height, he_origin)
                (temp/'QPI.tif').replace(qpi_out)
                (temp/'HE.tif').replace(he_out)
        records.append(dict(pair_id=pair_id, sample_id=pair['sample_id'],
                            qpi_roi=pair['qpi_roi'], he_roi=pair['he_roi'],
                            qpi_path=str(qpi_out), he_path=str(he_out),
                            width=width, height=height, qpi_transform=operation,
                            qpi_oriented_crop_x=qpi_origin[0], qpi_oriented_crop_y=qpi_origin[1],
                            he_crop_x=he_origin[0], he_crop_y=he_origin[1],
                            source_qpi=str(qpi_path), source_he=str(he_path)))
        print(f'{pair_id}: {width} x {height}', flush=True)
    fields = ['pair_id', 'sample_id', 'qpi_roi', 'he_roi', 'qpi_path', 'he_path',
              'width', 'height', 'qpi_transform', 'qpi_oriented_crop_x',
              'qpi_oriented_crop_y', 'he_crop_x', 'he_crop_y', 'source_qpi', 'source_he']
    with TemporaryDirectory(dir=output) as temp:
        manifest = Path(temp)/'samples.tsv'
        with manifest.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
            writer.writeheader()
            writer.writerows(records)
        manifest.replace(output/'samples.tsv')


if __name__ == '__main__':
    main()
