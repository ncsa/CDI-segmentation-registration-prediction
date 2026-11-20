#!/usr/bin/env python3
"""Native-resolution corrected-pair previews and SIFT registration.

Standalone: NumPy, OpenCV, tifffile, Zarr 2, Pillow. No local-script imports.
No downsampling, image filters, tissue masks or result acceptance thresholds.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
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


def crop_array(array, size):
    h, w = array.shape[:2]
    x, y = (w-size)//2, (h-size)//2
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x+size), min(h, y+size)
    out = np.zeros((size, size), dtype=array.dtype)
    out[y0-y:y1-y, x0-x:x1-x] = array[y0:y1, x0:x1]
    return out, [x, y]


def crop_matrix(origin):
    return np.array([[1., 0, -origin[0]], [0, 1., -origin[1]], [0, 0, 1.]])


def save_two(qpi, he, path):
    image = Image.new('RGB', (qpi.shape[1]+he.shape[1], max(qpi.shape[0], he.shape[0])))
    image.paste(Image.fromarray(qpi).convert('RGB'), (0, 0))
    image.paste(Image.fromarray(he), (qpi.shape[1], 0))
    image.save(path, format='JPEG', quality=95, subsampling=0)


def save_four(qpi, he, path, title):
    h, w = qpi.shape
    q = np.repeat(qpi[:, :, None], 3, axis=2)
    image = Image.new('RGB', (2*w, 2*(h+40)), 'white')
    draw = ImageDraw.Draw(image)
    panels = [('Oriented QPI', q), ('H&E', he)]
    for i, (label, pixels) in enumerate(panels):
        draw.text((i*w+8, 8), f'{title}: {label}', fill='black')
        image.paste(Image.fromarray(pixels), (i*w, 40))
    overlay = cv2.addWeighted(q, .5, he, .5, 0)
    draw.text((8, h+48), f'{title}: 50/50 overlay', fill='black')
    image.paste(Image.fromarray(overlay), (0, h+80))
    del overlay
    # Four cells per side, at native resolution.
    cells = ((np.arange(h)[:, None]//max(1, h//4) +
              np.arange(w)[None, :]//max(1, w//4)) % 2).astype(bool)
    checker = np.where(cells[:, :, None], q, he)
    draw.text((w+8, h+48), f'{title}: checkerboard', fill='black')
    image.paste(Image.fromarray(checker), (w, h+80))
    image.save(path, format='JPEG', quality=95, subsampling=0)


def sift_fit(qpi, he_green, model):
    detector = cv2.SIFT_create()
    print(f'SIFT native dimensions: QPI={qpi.shape}, H&E={he_green.shape}', flush=True)
    qkey, qdesc = detector.detectAndCompute(np.ascontiguousarray(qpi), None)
    hkey, hdesc = detector.detectAndCompute(np.ascontiguousarray(he_green), None)
    if qdesc is None or hdesc is None:
        raise RuntimeError('SIFT returned no descriptors for one of the images')
    # One nearest descriptor per QPI keypoint; no ratio/score-based match filter.
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    nearest = matcher.knnMatch(qdesc, hdesc, k=1)
    matches = [row[0] for row in nearest if row]
    qp = np.float32([qkey[m.queryIdx].pt for m in matches])
    hp = np.float32([hkey[m.trainIdx].pt for m in matches])
    estimate = {'similarity': cv2.estimateAffinePartial2D, 'affine': cv2.estimateAffine2D}[model]
    cv2.setRNGSeed(0)
    fitted, mask = estimate(hp, qp, method=cv2.RANSAC, ransacReprojThreshold=5.,
                            maxIters=10000, confidence=.999, refineIters=20)
    if fitted is None:
        raise RuntimeError('SIFT correspondences did not produce a transformation')
    matrix = np.vstack([fitted, [0, 0, 1.]])
    residual = np.linalg.norm((matrix @ np.c_[hp, np.ones(len(hp))].T).T[:, :2]-qp, axis=1)
    inside = mask.ravel().astype(bool)
    scales = np.linalg.svd(matrix[:2, :2], compute_uv=False)
    return matrix, dict(qpi_keypoints=len(qkey), he_keypoints=len(hkey),
        descriptor_pairs=len(matches), inliers=int(inside.sum()),
        median_residual_all_pairs_native_pixels=float(np.median(residual)),
        median_residual_inliers_native_pixels=float(np.median(residual[inside])) if inside.any() else None,
        translation_xy=matrix[:2, 2].tolist(), principal_scales=scales.tolist(),
        linear_determinant=float(np.linalg.det(matrix[:2, :2])),
        matching='One nearest SIFT descriptor; no custom ratio or score filtering; RANSAC estimates the model')


def sample_he(source, matrix, origin, size):
    """Render only the requested QPI field from original H&E pixels."""
    inverse = np.linalg.inv(matrix)
    result = np.zeros((size, size, 3), dtype='uint8')
    for y in range(0, size, 256):
        for x in range(0, size, 256):
            h, w = min(256, size-y), min(256, size-x)
            yy, xx = np.indices((h, w), dtype='float64')
            xx += origin[0]+x
            yy += origin[1]+y
            sx = inverse[0, 0]*xx+inverse[0, 1]*yy+inverse[0, 2]
            sy = inverse[1, 0]*xx+inverse[1, 1]*yy+inverse[1, 2]
            x0, x1 = max(0, int(np.floor(sx.min()))-1), min(source.width, int(np.ceil(sx.max()))+2)
            y0, y1 = max(0, int(np.floor(sy.min()))-1), min(source.height, int(np.ceil(sy.max()))+2)
            if x1 > x0 and y1 > y0:
                pixels = source.read(x0, y0, x1-x0, y1-y0)
                result[y:y+h, x:x+w] = cv2.remap(np.ascontiguousarray(pixels),
                    (sx-x0).astype('float32'), (sy-y0).astype('float32'),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return result


def process(args):
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    report = dict(qpi_file=str(args.qpi_file), he_file=str(args.he_file), mode=args.mode,
                  qpi_transform=args.transform, crop_size=args.crop_size,
                  model=args.model, resolution='Native pixels; no downsampling',
                  image_preprocessing='QPI linear min-max conversion to uint8 only; no image filtering',
                  before_file=str(prefix)+'_before.jpg', after_file=str(prefix)+'_after.jpg')
    with Source(args.qpi_file) as qsource, Source(args.he_file) as hsource:
        report['source_dimensions_yx'] = dict(qpi=[qsource.height, qsource.width], he=[hsource.height, hsource.width])
        hcenter, horigin = hsource.center(args.crop_size)
        if args.mode == 'whole':
            qraw = qsource.read(0, 0, qsource.width, qsource.height, channel=0)[:, :, 0]
            qoriented, operation = orient(qraw, args.transform)
            qcenter_raw, qorigin = crop_array(qoriented, args.crop_size)
            qcenter, center_bounds = qpi_uint8(qcenter_raw)
            del qcenter_raw
            qmatch, bounds = qpi_uint8(qoriented)
            del qoriented, qraw
            he_match = hsource.read(0, 0, hsource.width, hsource.height, channel=1)[:, :, 0]
            qoriginal_to_working = operation
            he_original_to_working = np.eye(3)
        else:
            qraw, qorigin = qsource.center(args.crop_size, channel=0)
            qoriented, operation = orient(qraw[:, :, 0], args.transform)
            qcenter, bounds = qpi_uint8(qoriented)
            del qoriented, qraw
            qmatch = qcenter
            he_match = hcenter[:, :, 1]
            qoriginal_to_working = operation @ crop_matrix(qorigin)
            he_original_to_working = crop_matrix(horigin)
            center_bounds = bounds
        report.update(qpi_linear_range=bounds, qpi_center_display_linear_range=center_bounds, qpi_center_origin_xy=qorigin, he_center_origin_xy=horigin,
                      original_QPI_to_working= qoriginal_to_working.tolist())
        if args.mode == 'preview':
            filename = str(prefix)+'_side_by_side.jpg'
            save_two(qcenter, hcenter, filename)
            report.update(calculation_status='preview_saved', image_file=filename)
            report.pop('before_file')
            report.pop('after_file')
        else:
            save_four(qcenter, hcenter, report['before_file'], 'Before SIFT; independent center crops')
            report['matching_dimensions_yx'] = dict(qpi=list(qmatch.shape), he=list(he_match.shape))
            try:
                fitted, diagnostics = sift_fit(qmatch, he_match, args.model)
            except Exception as exc:
                report.update(calculation_status='transform_unavailable', error=f'{type(exc).__name__}: {exc}')
                save_four(qcenter, hcenter, report['after_file'], 'NO TRANSFORM ESTIMATED; unregistered')
            else:
                # Retain every returned fit, independent of inversion/rendering outcome.
                report.update(calculation_status='transform_estimated',
                              working_HE_to_oriented_QPI=fitted.tolist(), **diagnostics)
                original = np.linalg.inv(qoriginal_to_working) @ fitted @ he_original_to_working
                report['original_HE_to_original_QPI'] = original.tolist()
                try:
                    report['original_QPI_to_original_HE'] = np.linalg.inv(original).tolist()
                except np.linalg.LinAlgError as exc:
                    report['inverse_error'] = str(exc)
                try:
                    if args.mode == 'whole':
                        after = sample_he(hsource, fitted, qorigin, args.crop_size)
                    else:
                        after = cv2.warpAffine(hcenter, fitted[:2], (args.crop_size, args.crop_size),
                                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                    save_four(qcenter, after, report['after_file'], 'After SIFT')
                    report['after_render_status'] = 'saved'
                except Exception as exc:
                    report['after_render_status'] = f'{type(exc).__name__}: {exc}'
                    save_four(qcenter, hcenter, report['after_file'], 'RENDER UNAVAILABLE; unregistered')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qpi-file', type=Path, required=True)
    parser.add_argument('--he-file', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    parser.add_argument('--crop-size', type=int, required=True)
    parser.add_argument('--transform', choices=['identity', 'transpose', 'rotate_cw90', 'flip_lr'], required=True)
    parser.add_argument('--mode', choices=['preview', 'center', 'whole'], required=True)
    parser.add_argument('--model', choices=['similarity', 'affine'], default='similarity')
    args = parser.parse_args()
    report = process(args)
    Path(str(args.output_prefix)+'_result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
