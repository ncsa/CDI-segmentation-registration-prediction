#!/usr/bin/env python3
"""Transform native center crops and save a side-by-side JPEG."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import tifffile
import zarr


class Source:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.tif = tifffile.TiffFile(self.path)
        series = self.tif.series[0]
        self.axes, self.shape = series.axes, series.shape
        self.dim = dict(zip(self.axes, self.shape))
        self.height, self.width = self.dim['Y'], self.dim['X']
        self.channels = self.dim.get('C', 1)*self.dim.get('S', 1)
        self.dtype = series.dtype
        self.store = series.aszarr()
        self.array = zarr.open(self.store, mode='r')
        return self

    def __exit__(self, *exc):
        self.store.close()
        self.tif.close()

    def read(self, x, y, width, height, channel=None):
        """Original pixel rectangle; black only outside the source extent."""
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.width, x+width), min(self.height, y+height)
        nchan = self.channels if channel is None else 1
        output = np.zeros((height, width, nchan), dtype=self.dtype)
        if x1 > x0 and y1 > y0:
            slices = {'Y': slice(y0, y1), 'X': slice(x0, x1)}
            kept = 'YX'
            for axis in 'CS':
                if channel is None:
                    slices[axis] = slice(None)
                    kept += axis
                else:
                    slices[axis] = channel if self.dim.get(axis, 1) > 1 else 0
            keys = tuple(slices.get(a, 0) for a in self.axes)
            raw = np.asarray(self.array[keys])
            remaining = ''.join(a for a in self.axes if a in kept)
            order = [remaining.index('Y'), remaining.index('X')]+[i for i, a in enumerate(remaining) if a in 'CS']
            raw = raw.transpose(order).reshape(y1-y0, x1-x0, nchan)
            output[y0-y:y1-y, x0-x:x1-x] = raw
        return output

    def center(self, size, channel=None):
        origin = [(self.width-size)//2, (self.height-size)//2]
        return self.read(*origin, size, size, channel=channel), origin

def orient(image, operation):
    """Interpolation-free QPI orientation, plus original-to-oriented matrix."""
    h, w = image.shape[:2]
    matrices = {
        'identity': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        'transpose': [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        'rotate_cw90': [[0, -1, h-1], [1, 0, 0], [0, 0, 1]],
        'flip_lr': [[-1, 0, w-1], [0, 1, 0], [0, 0, 1]],
    }
    operations = {'identity': lambda a: a, 'transpose': lambda a: a.T,
                  'rotate_cw90': lambda a: np.rot90(a, -1),
                  'flip_lr': lambda a: a[:, ::-1]}
    return operations[operation](image), np.asarray(matrices[operation], dtype=float)

def qpi_uint8(raw):
    """Linear full-range conversion only; no percentiles, CLAHE or smoothing."""
    low, high = float(np.min(raw)), float(np.max(raw))
    out = np.empty(raw.shape, dtype='uint8')
    # Row blocks limit conversion temporaries, without changing pixel spacing.
    for y in range(0, raw.shape[0], 256):
        values = raw[y:y+256].astype('float64')
        out[y:y+256] = ((values-low)/max(high-low, 1e-12)*255).astype('uint8')
    return out, [low, high]

def save_two(qpi, he, path):
    image = Image.new('RGB', (qpi.shape[1]+he.shape[1], max(qpi.shape[0], he.shape[0])))
    image.paste(Image.fromarray(qpi).convert('RGB'), (0, 0))
    image.paste(Image.fromarray(he), (qpi.shape[1], 0))
    image.save(path, format='JPEG', quality=95, subsampling=0)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qpi-file', type=Path, required=True)
    parser.add_argument('--he-file', type=Path, required=True)
    parser.add_argument('--output-file', type=Path, required=True)
    parser.add_argument('--crop-size', type=int, required=True)
    parser.add_argument('--transform', choices=['identity', 'transpose', 'rotate_cw90', 'flip_lr'], required=True)
    args = parser.parse_args()
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with Source(args.qpi_file) as qpi, Source(args.he_file) as he:
        qcrop, _ = qpi.center(args.crop_size, channel=0)
        hcrop, _ = he.center(args.crop_size)
        qcrop, _ = orient(qcrop[:, :, 0], args.transform)
        display, _ = qpi_uint8(qcrop)
        save_two(display, hcrop, args.output_file)
    print(f'Saved {args.output_file}: transformed QPI left, corrected H&E right')

if __name__ == '__main__':
    main()
