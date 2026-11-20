#!/usr/bin/env python3
"""Transpose QPI center, refine bounded translation only, save JPEG comparisons.

Standalone; uses OpenCV and SciPy in the existing Palom environment. Original TIFFs are read-only.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize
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


def translation_fit(qpi, he_green, max_shift, match_size):
    """Optimize edge-magnitude correlation; identity always remains a candidate.

    Fixed interior evaluation pixels prevent translating into a small favorable
    overlap. No scale, rotation, shear or reflection parameter is optimized.
    """
    size = qpi.shape[0]
    side = min(size, match_size)
    ratio = side/size
    limit = max_shift*ratio
    margin = int(np.ceil(limit))+2
    if 2*margin >= side-8:
        raise ValueError('Translation bound leaves too little interior for comparison')
    def edges(image):
        small = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA).astype('float32')
        small = cv2.GaussianBlur(small, (0, 0), 1.5)
        gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
        edge = cv2.magnitude(gx, gy)
        cap = float(np.percentile(edge, 99))
        return np.clip(edge, 0, cap) if cap > 0 else edge
    fixed, moving = edges(qpi), edges(he_green)
    target = fixed[margin:-margin, margin:-margin].astype('float64')
    target -= target.mean()
    norm = float(np.linalg.norm(target))
    if norm < 1e-12 or float(np.std(moving)) < 1e-12:
        raise ValueError('Insufficient edge variation for translation refinement')
    def score(shift):
        dx, dy = shift
        warped = cv2.warpAffine(moving, np.array([[1., 0, dx], [0, 1., dy]]),
                               (side, side), flags=cv2.INTER_LINEAR)
        sample = warped[margin:-margin, margin:-margin].astype('float64')
        sample -= sample.mean()
        denominator = norm*float(np.linalg.norm(sample))
        return float(np.sum(target*sample)/denominator) if denominator > 1e-12 else -1.
    candidates = [(np.zeros(2), score([0., 0.]))]
    window = cv2.createHanningWindow((side, side), cv2.CV_32F)
    phase_shift, response = cv2.phaseCorrelate(fixed.copy(), moving.copy(), window)
    proposal = -np.asarray(phase_shift)
    starts = [np.zeros(2)]
    if np.isfinite(proposal).all() and np.max(np.abs(proposal)) <= limit:
        starts.append(proposal)
        candidates.append((proposal, score(proposal)))
    optimizations = []
    for start in starts:
        result = minimize(lambda shift: -score(shift), start, method='Powell',
                          bounds=[(-limit, limit)]*2,
                          options={'xtol': .05, 'ftol': 1e-6, 'maxiter': 80})
        optimizations.append(dict(success=bool(result.success), message=str(result.message)))
        if np.isfinite(result.x).all() and np.max(np.abs(result.x)) <= limit+1e-6:
            candidates.append((result.x, score(result.x)))
    # Compare every proposed H&E shift with its reverse on the same QPI interior.
    reversed_candidates = [(-shift, score(-shift)) for shift, _ in candidates]
    shift, best_score = max(candidates + reversed_candidates, key=lambda candidate: candidate[1])
    native_shift = shift/ratio
    working = np.array([[1., 0, native_shift[0]], [0, 1., native_shift[1]], [0, 0, 1.]])
    return working, dict(method='Bounded translation on smoothed edge-magnitude normalized correlation',
        shift_HE_to_transposed_QPI_native_xy=native_shift.tolist(), max_shift_per_axis_native=max_shift,
        matching_side=side, before_edge_correlation=candidates[0][1], after_edge_correlation=best_score,
        reverse_shift_edge_correlation=score(-shift),
        phase_correlation_displacement_matching_xy=list(phase_shift),
        phase_correlation_response=float(response), optimizer_runs=optimizations,
        at_search_boundary=bool(np.max(np.abs(native_shift)) >= max_shift-1),
        note='Identity retained if no candidate improves the score; score is not biological accuracy')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qpi-file', type=Path, required=True)
    parser.add_argument('--he-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--crop-size', type=int, required=True)
    parser.add_argument('--panel-size', type=int, default=2048, help='JPEG panel side')
    parser.add_argument('--max-shift', type=float, required=True, help='Maximum absolute translation per axis, native pixels')
    parser.add_argument('--match-size', type=int, default=2048)
    parser.add_argument('--shift-xy', type=float, nargs=2, metavar=('DX', 'DY'),
                        help='Apply a specified H&E shift in native pixels, positive right/down')
    args = parser.parse_args()
    if min(args.crop_size, args.panel_size, args.match_size) < 32 or not 0 < args.max_shift < args.crop_size/4:
        parser.error('Sizes >=32 and 0 < max-shift < crop-size/4 required')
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
    panel(qdisplay, he, args.output_dir/'before.jpg', 'Before translation', args.panel_size)
    metadata = dict(qpi_path=str(args.qpi_file), he_path=str(args.he_file), crop_size=args.crop_size,
                    qpi_crop_origin_xy=qorigin, he_crop_origin_xy=horigin,
                    qpi_operation='Transpose center crop: UL/LR fixed, UR/LL exchanged',
                    matching_resolution='Reduced center views for translation; native pixels for output',
                    qpi_display_percentiles_1_99=bounds, review_status='unreviewed')
    try:
        if args.shift_xy is None:
            working, diagnostics = translation_fit(qdisplay, he[:, :, 1], args.max_shift, args.match_size)
        else:
            dx, dy = args.shift_xy
            working = np.array([[1., 0., dx], [0., 1., dy], [0., 0., 1.]])
            diagnostics = dict(method='Manual translation',
                               shift_HE_to_transposed_QPI_native_xy=[dx, dy])
        original = original_mapping(working, qorigin, horigin)
        inverse = np.linalg.inv(original)
        aligned = cv2.warpAffine(he, working[:2], (args.crop_size, args.crop_size),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        panel(qdisplay, aligned, args.output_dir/'after.jpg', 'After translation', args.panel_size)
        metadata.update(status='transform_estimated',
            HE_crop_to_transposed_QPI_crop=working.tolist(),
            original_HE_to_original_QPI=original.tolist(), original_QPI_to_original_HE=inverse.tolist(),
            shift_axes='Move H&E relative to transposed QPI. Positive x is right and positive y is down.',
            **diagnostics,
            after_note='H&E center crop warped onto transposed QPI center; outside-source areas are black')
    except Exception as exc:
        metadata.update(status='calculation_error', message=f'{type(exc).__name__}: {exc}')
    (args.output_dir/'transform.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata, indent=2))
    return int(metadata['status'] == 'calculation_error')


if __name__ == '__main__':
    raise SystemExit(main())
