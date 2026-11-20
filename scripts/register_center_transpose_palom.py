#!/usr/bin/env python3
"""Transpose a QPI center crop, fit Palom to H&E center, save JPEG comparisons.

Standalone; requires the existing Palom environment. Original TIFFs are read-only.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
import cv2
import numpy as np
from PIL import Image, ImageDraw
from palom import register
import tifffile
import zarr


def crop_center(path, size, channels):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes, shape = series.axes, series.shape
        if axes.count('Y') != 1 or axes.count('X') != 1:
            raise ValueError(f'{path}: unsupported spatial axes {axes}')
        if any(n != 1 for a, n in zip(axes, shape) if a not in 'YXCS'):
            raise ValueError(f'{path}: unsupported stack {axes} {shape}')
        count = int(np.prod([n for a, n in zip(axes, shape) if a in 'CS']))
        if count != channels:
            raise ValueError(f'{path}: expected {channels} channels, found {count}')
        h, w = shape[axes.index('Y')], shape[axes.index('X')]
        if min(h, w) < size:
            raise ValueError(f'{path}: {w}x{h} cannot supply a {size}-square center')
        x, y = (w-size)//2, (h-size)//2
        slices = tuple(slice(y, y+size) if a == 'Y' else slice(x, x+size) if a == 'X'
                       else slice(None) if a in 'CS' else 0 for a in axes)
        store = series.aszarr()
        try:
            raw = np.asarray(zarr.open(store, mode='r')[slices])
        finally:
            store.close()
        kept = ''.join(a for a in axes if a in 'YXCS')
        order = [kept.index('Y'), kept.index('X')]+[i for i, a in enumerate(kept) if a in 'CS']
        raw = raw.transpose(order).reshape(size, size, channels)
        return (raw[:, :, 0] if channels == 1 else raw), [x, y]


def display_qpi(raw):
    valid = np.isfinite(raw) & (raw != 0)
    low, high = np.percentile(raw[valid], [1, 99]) if valid.any() else (0, 1)
    high = max(float(high), float(low)+1e-6)
    values = np.nan_to_num(raw.astype('float32'), nan=float(low), posinf=high, neginf=float(low))
    out = (np.clip((values-low)/(high-low), 0, 1)*255).astype('uint8')
    out = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(out)
    out[~valid] = 0
    return out, [float(low), high]


def panel(qpi, he, path, title, side):
    side = min(side, qpi.shape[0])
    q = cv2.resize(qpi, (side, side), interpolation=cv2.INTER_AREA)
    q = np.repeat(q[:, :, None], 3, axis=2)
    h = cv2.resize(he, (side, side), interpolation=cv2.INTER_AREA)
    yy, xx = np.indices((side, side))
    check = (yy//max(1, side//4)+xx//max(1, side//4)) % 2
    sheet = Image.new('RGB', (2*side, 2*(side+40)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (label, image) in enumerate([
        ('Transposed QPI', q), ('H&E', h),
        ('50/50 overlay', cv2.addWeighted(q, .5, h, .5, 0)),
        ('Checkerboard', np.where(check[:, :, None], q, h)),
    ]):
        x, y = i % 2*side, i//2*(side+40)
        draw.text((x+8, y+8), f'{title}: {label}', fill='black')
        sheet.paste(Image.fromarray(image), (x, y+40))
    sheet.save(path, quality=95, subsampling=0)


def original_mapping(working, qorigin, horigin):
    qcrop = np.array([[1., 0, -qorigin[0]], [0, 1., -qorigin[1]], [0, 0, 1.]])
    hcrop = np.array([[1., 0, -horigin[0]], [0, 1., -horigin[1]], [0, 0, 1.]])
    transpose = np.array([[0., 1, 0], [1., 0, 0], [0, 0, 1.]])
    # working maps H&E crop -> transposed QPI crop.
    return np.linalg.inv(transpose @ qcrop) @ working @ hcrop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qpi-file', type=Path, required=True)
    parser.add_argument('--he-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--crop-size', type=int, required=True)
    parser.add_argument('--panel-size', type=int, default=2048, help='JPEG panel side; matching remains at native crop resolution')
    parser.add_argument('--keypoints', type=int, default=8000)
    args = parser.parse_args()
    if min(args.crop_size, args.panel_size) < 1 or args.keypoints < 100:
        parser.error('Positive sizes and keypoints >= 100 required')
    if not args.output_dir.is_dir() or any(args.output_dir.iterdir()):
        parser.error('Create an empty output directory first')
    qpi, qorigin = crop_center(args.qpi_file, args.crop_size, 1)
    he, horigin = crop_center(args.he_file, args.crop_size, 3)
    if he.dtype != np.uint8:
        parser.error('Expected uint8 RGB H&E')
    # UL and LR fixed, UR and LL exchanged. No interpolation or resizing.
    qpi = np.ascontiguousarray(qpi.T)
    qdisplay, bounds = display_qpi(qpi)
    del qpi
    panel(qdisplay, he, args.output_dir/'before.jpg', 'Before affine', args.panel_size)
    metadata = dict(qpi_path=str(args.qpi_file), he_path=str(args.he_file), crop_size=args.crop_size,
                    qpi_crop_origin_xy=qorigin, he_crop_origin_xy=horigin,
                    qpi_operation='Transpose center crop: UL/LR fixed, UR/LL exchanged',
                    matching_resolution='Native center crops; no resize',
                    qpi_display_percentiles_1_99=bounds, review_status='unreviewed')
    try:
        cv2.setRNGSeed(0)
        fitted, mask = register.ensambled_match(qdisplay, np.ascontiguousarray(he[:, :, 1]),
            n_keypoints=args.keypoints, return_match_mask=True, auto_mask=False, plot_match_result=False)
        if fitted is None:
            raise ValueError('Palom returned no transformation')
        working = np.vstack([fitted, [0, 0, 1]])
        if not np.isfinite(working).all():
            raise ValueError('Palom returned a nonfinite transformation')
        original = original_mapping(working, qorigin, horigin)
        inverse = np.linalg.inv(original)
        aligned = cv2.warpAffine(he, working[:2], (args.crop_size, args.crop_size),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        panel(qdisplay, aligned, args.output_dir/'after.jpg', 'After affine', args.panel_size)
        metadata.update(status='transform_estimated',
            HE_crop_to_transposed_QPI_crop=working.tolist(),
            original_HE_to_original_QPI=original.tolist(), original_QPI_to_original_HE=inverse.tolist(),
            inliers=int(np.count_nonzero(mask)) if mask is not None else 0,
            candidate_matches=int(mask.size) if mask is not None else 0,
            after_note='H&E center crop warped onto transposed QPI center; outside-source areas are black')
    except Exception as exc:
        metadata.update(status='calculation_error', message=f'{type(exc).__name__}: {exc}')
    (args.output_dir/'transform.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata, indent=2))
    return int(metadata['status'] == 'calculation_error')


if __name__ == '__main__':
    raise SystemExit(main())
