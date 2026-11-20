#!/usr/bin/env python3
"""Whole-image SURF registration; only center-region before/after JPEG visuals.

Requires NumPy, OpenCV built with contrib + OPENCV_ENABLE_NONFREE=ON,
tifffile, Zarr 2, Dask and Pillow. No imports from other local scripts.
"""
import argparse
import contextlib
import json
from pathlib import Path

import cv2
import dask.array as da
import numpy as np
from PIL import Image, ImageDraw
import tifffile
import zarr


@contextlib.contextmanager
def open_image(path):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes = series.axes
        store = series.aszarr()
        try:
            array = da.from_zarr(zarr.open(store, mode='r'))
            for i in range(len(axes)-1, -1, -1):
                if axes[i] not in 'YXCS':
                    if array.shape[i] != 1:
                        raise ValueError(f'Unsupported image stack: {axes}')
                    array = da.take(array, 0, axis=i)
                    axes = axes[:i]+axes[i+1:]
            if axes.count('Y') != 1 or axes.count('X') != 1:
                raise ValueError(f'Cannot identify spatial axes: {axes}')
            array = array.transpose([i for i, a in enumerate(axes) if a in 'CS']+
                                    [axes.index('Y'), axes.index('X')])
            yield array.reshape((-1, array.shape[-2], array.shape[-1]))
        finally:
            store.close()


def stretch(raw):
    valid = np.isfinite(raw) & (raw != 0)
    low, high = np.percentile(raw[valid], [1, 99]) if valid.any() else (0, 1)
    high = max(float(high), float(low)+1e-6)
    values = np.nan_to_num(raw.astype('float32'), nan=float(low), posinf=high, neginf=float(low))
    out = (np.clip((values-low)/(high-low), 0, 1)*255).astype('uint8')
    out[~valid] = 0
    return out


def thumbnail(array, factor):
    # Mean-pool complete blocks; both modalities use exactly the same reduction.
    h, w = array.shape[-2:]
    reduced = da.coarsen(np.mean, array[:, :h//factor*factor, :w//factor*factor],
                         {1: factor, 2: factor}, trim_excess=True)
    return reduced.compute(scheduler='synchronous')


def rotation_map(shape, degrees):
    h, w = shape
    return np.array({
        0: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        90: [[0, 1, 0], [-1, 0, w-1], [0, 0, 1]],
        180: [[-1, 0, w-1], [0, -1, h-1], [0, 0, 1]],
        270: [[0, -1, h-1], [1, 0, 0], [0, 0, 1]],
    }[degrees], dtype=float)


def fit(surf, qkey, qdesc, moving, args):
    hkey, hdesc = surf.detectAndCompute(moving, None)
    if qdesc is None or hdesc is None or len(hdesc) < 2:
        raise ValueError('Not enough SURF descriptors')
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(qdesc, hdesc, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < args.ratio*pair[1].distance]
    if len(matches) < 3:
        raise ValueError(f'Only {len(matches)} descriptor-ratio matches; no transform computed')
    qpoints = np.float32([qkey[m.queryIdx].pt for m in matches])
    hpoints = np.float32([hkey[m.trainIdx].pt for m in matches])
    estimator = cv2.estimateAffinePartial2D if args.model == 'similarity' else cv2.estimateAffine2D
    cv2.setRNGSeed(0)
    matrix, mask = estimator(hpoints, qpoints, method=cv2.RANSAC,
                             ransacReprojThreshold=args.ransac_threshold,
                             maxIters=10000, confidence=.999, refineIters=20)
    if matrix is None or not np.isfinite(matrix).all():
        raise ValueError('No finite transformation returned')
    matrix = np.vstack([matrix, [0, 0, 1]])
    residuals = np.linalg.norm((matrix @ np.c_[hpoints, np.ones(len(hpoints))].T).T[:, :2]-qpoints, axis=1)
    inlier = mask.ravel().astype(bool)
    return matrix, dict(candidate_matches=len(matches), inliers=int(inlier.sum()),
                        inlier_median_residual_thumbnail_pixels=float(np.median(residuals[inlier])) if inlier.any() else None,
                        matched_QPI_thumbnail_xy=qpoints.tolist(),
                        matched_rotated_HE_thumbnail_xy=hpoints.tolist(),
                        inlier_mask=inlier.tolist())


def sample_he(he, he_to_qpi, origin, size):
    """Read only source regions needed to render the QPI center grid, blockwise."""
    inv = np.linalg.inv(he_to_qpi)
    output = np.zeros((size, size, 3), dtype='uint8')
    height, width = he.shape[-2:]
    for y in range(0, size, 512):
        for x in range(0, size, 512):
            bh, bw = min(512, size-y), min(512, size-x)
            yy, xx = np.indices((bh, bw), dtype='float64')
            xx += origin[0]+x
            yy += origin[1]+y
            sx = inv[0, 0]*xx+inv[0, 1]*yy+inv[0, 2]
            sy = inv[1, 0]*xx+inv[1, 1]*yy+inv[1, 2]
            x0, x1 = max(0, int(np.floor(sx.min()))-1), min(width, int(np.ceil(sx.max()))+2)
            y0, y1 = max(0, int(np.floor(sy.min()))-1), min(height, int(np.ceil(sy.max()))+2)
            if x1 <= x0 or y1 <= y0:
                continue
            raw = he[:, y0:y1, x0:x1].compute(scheduler='synchronous').transpose(1, 2, 0)
            output[y:y+bh, x:x+bw] = cv2.remap(np.ascontiguousarray(raw),
                (sx-x0).astype('float32'), (sy-y0).astype('float32'),
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return output


def four_panel(qpi, he, path, title, panel_size, divisions):
    side = min(panel_size, qpi.shape[0])
    q = cv2.resize(qpi, (side, side), interpolation=cv2.INTER_AREA)
    h = cv2.resize(he, (side, side), interpolation=cv2.INTER_AREA)
    q = np.repeat(q[:, :, None], 3, axis=2)
    overlay = cv2.addWeighted(q, .5, h, .5, 0)
    yy, xx = np.indices((side, side))
    cells = (yy//max(1, side//divisions)+xx//max(1, side//divisions)) % 2
    checker = np.where(cells[:, :, None], q, h)
    sheet = Image.new('RGB', (2*side, 2*(side+40)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (label, image) in enumerate([('QPI', q), ('H&E', h), ('50/50 overlay', overlay), ('Checkerboard', checker)]):
        x, y = i % 2*side, i//2*(side+40)
        draw.text((x+8, y+8), f'{title} | {label}', fill='black')
        sheet.paste(Image.fromarray(image), (x, y+40))
    sheet.save(path, quality=95, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qpi-file', type=Path, required=True)
    parser.add_argument('--he-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--crop-size', type=int, default=8192)
    parser.add_argument('--match-size', type=int, default=4000, help='Largest whole-image thumbnail dimension')
    parser.add_argument('--panel-size', type=int, default=2048, help='Display side per panel; crop field of view remains crop-size')
    parser.add_argument('--checker-divisions', type=int, default=4)
    parser.add_argument('--hessian-threshold', type=float, default=400)
    parser.add_argument('--ratio', type=float, default=.75)
    parser.add_argument('--ransac-threshold', type=float, default=5, help='Thumbnail pixels')
    parser.add_argument('--model', choices=['similarity', 'affine'], default='similarity')
    parser.add_argument('--invert-he', action='store_true', help='Invert H&E green for matching only')
    args = parser.parse_args()
    if min(args.crop_size, args.match_size, args.panel_size, args.checker_divisions) < 1 or not 0 < args.ratio < 1 or args.ransac_threshold <= 0 or args.hessian_threshold <= 0:
        parser.error('Invalid size, ratio or detector/fitting parameter')
    if not args.output_dir.is_dir() or any(args.output_dir.iterdir()):
        parser.error('Create an empty output directory first')
    try:
        surf = cv2.xfeatures2d.SURF_create(hessianThreshold=args.hessian_threshold, upright=False)
    except (AttributeError, cv2.error):
        parser.error('SURF unavailable: use OpenCV compiled with opencv_contrib and OPENCV_ENABLE_NONFREE=ON. No alternative detector is silently substituted.')
    results = []
    with open_image(args.qpi_file) as qpi, open_image(args.he_file) as he:
        if qpi.shape[0] != 1 or he.shape[0] != 3 or he.dtype != np.uint8:
            parser.error('Expected single-channel QPI and uint8 RGB H&E')
        h, w = qpi.shape[-2:]
        if min(h, w) < args.crop_size:
            parser.error('QPI cannot supply the requested center crop')
        origin = [(w-args.crop_size)//2, (h-args.crop_size)//2]
        x, y = origin
        qcenter = stretch(qpi[0, y:y+args.crop_size, x:x+args.crop_size].compute(scheduler='synchronous'))
        factor = max(1, int(np.ceil(max(*qpi.shape[-2:], *he.shape[-2:])/args.match_size)))
        qthumb = stretch(thumbnail(qpi, factor)[0])
        hthumb = thumbnail(he[1:2], factor)[0].clip(0, 255).astype('uint8')
        if args.invert_he:
            hthumb = 255-hthumb
        qkey, qdesc = surf.detectAndCompute(qthumb, None)
        # Original pixel centers -> pooled pixel centers, equal reduction for both.
        scale = np.array([[1/factor, 0, (1/factor-1)/2], [0, 1/factor, (1/factor-1)/2], [0, 0, 1.]])
        for rotation in [0, 90, 180, 270]:
            prefix = args.output_dir/f'rot{rotation:03d}'
            r = rotation_map(hthumb.shape, rotation)
            initial = np.linalg.inv(scale) @ r @ scale
            metadata = dict(rotation_ccw_degrees=rotation, qpi_path=str(args.qpi_file), he_path=str(args.he_file),
                model=args.model, reduction_factor=factor, QPI_original_shape_yx=list(qpi.shape[-2:]),
                HE_original_shape_yx=list(he.shape[-2:]), QPI_thumbnail_shape_yx=list(qthumb.shape),
                HE_thumbnail_shape_yx=list(hthumb.shape), center_origin_QPI_xy=origin, crop_size=args.crop_size,
                registration_scope='whole image; complete mean-pooling blocks',
                before_definition='Explicit whole-image quarter-turn only, with no fitted correction; sampled on QPI center grid',
                invert_he_matching_only=args.invert_he, review_status='unreviewed')
            try:
                before = sample_he(he, initial, origin, args.crop_size)
                four_panel(qcenter, before, str(prefix)+'_before.jpg', f'{rotation}deg before', args.panel_size, args.checker_divisions)
                del before
                moving = np.ascontiguousarray(np.rot90(hthumb, rotation//90))
                working, diagnostics = fit(surf, qkey, qdesc, moving, args)
                original = np.linalg.inv(scale) @ working @ r @ scale
                after = sample_he(he, original, origin, args.crop_size)
                four_panel(qcenter, after, str(prefix)+'_after.jpg', f'{rotation}deg after', args.panel_size, args.checker_divisions)
                del after
                metadata.update(status='transform_estimated', original_HE_to_QPI=original.tolist(),
                    original_QPI_to_HE=np.linalg.inv(original).tolist(),
                    rotated_thumbnail_HE_to_QPI=working.tolist(), **diagnostics)
            except Exception as exc:
                metadata.update(status='calculation_error', message=f'{type(exc).__name__}: {exc}')
            Path(str(prefix)+'_result.json').write_text(json.dumps(metadata, indent=2)+'\n')
            results.append(metadata)
            print(f'{rotation} degrees: {metadata["status"]}', flush=True)
    (args.output_dir/'results.json').write_text(json.dumps(results, indent=2)+'\n')
    return int(any(r['status'] == 'calculation_error' for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
